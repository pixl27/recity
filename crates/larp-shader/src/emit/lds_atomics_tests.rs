//! A console wave of 64 lanes that takes two LDS counters with returning atomics, on a host
//! of 32-lane waves: split into two host waves, each counter is raced for on its own and the
//! two waves may take them in different orders, where the console's one wave takes both in
//! its lanes' order (CS_Visibility, 369cbe906ea72764: an emitter's sort-key prefix and its
//! sorted buffer's base, vodka v0.7.1). The form chosen is then the lane pairs, or none.
//! Hand-written programs only.

use super::{HostShader, lane_pairs, lower, paired_or_refused};
use crate::dxbc::Container;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{ShaderError, io, ir, resource, structure};

const EMPTY: Container<'static> = Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };

/// One console wave of 64 threads with `lds_bytes` of group memory: s0..s3 copied to v1..v4,
/// `body`, then v0 stored at byte 0 of the UAV whose descriptor the table at s4 holds.
fn compute(body: &[u32], lds_bytes: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        125 << 25,
    ];
    for i in 0..4 {
        words.push(0x7E00_0200 | (i + 1) << 17 | i); // v_mov_b32 v(i+1), s(i)
    }
    words.extend_from_slice(body);
    words.extend([
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        0xBF81_0000, // s_endpgm
    ]);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | lds_bytes.div_ceil(512) << 15, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `body` lowered as it is (no other form) and emitted, on a host of 32-lane waves
/// (`wave32`) or 64.
fn lowered_and_emitted(body: &[u32], wave32: bool) -> (lower::Lowered, Result<HostShader, ShaderError>, NativeProgram, ir::Program) {
    let native = compute(body, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    let was = lower::TEST_HOST_WAVE32.replace(Some(wave32));
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lowering");
    let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE32.set(was);
    (l, emitted, native, p)
}

/// Two `ds_add_rtn_u32` on dwords of their own (offsets 8 and 12), the sum of what each
/// lane got back in v0.
const TWO_COUNTERS: [u32; 8] = [
    0x7E0A_0280, // v_mov_b32 v5, 0
    0x4A0C_0181, // v_add_nc_u32 v6, 1, v0
    0xD880_0008,
    0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
    0xD880_000C,
    0x0800_0605, // ds_add_rtn_u32 v8, v5, v6 offset:12
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x4A00_1107, // v_add_nc_u32 v0, v7, v8
];

#[test]
fn two_returning_lds_counters_in_a_split_console_wave_take_the_lane_pairs() {
    let (l, emitted, native, p) = lowered_and_emitted(&TWO_COUNTERS, true);
    assert!(l.split_lds_atomics, "two counters raced for by two host waves");
    assert!(l.lds_meetings[0] > 0, "the split form meets at its LDS accesses: {:?}", l.lds_meetings);
    let emitted = emitted.expect("emitted");
    assert_ne!(emitted.dxil, l.dxil, "not the split form");
    let was = lower::TEST_HOST_WAVE32.replace(Some(true));
    let (paired, wave) = lane_pairs(&EMPTY, &native, &p).expect("lane pairs");
    lower::TEST_HOST_WAVE32.set(was);
    assert_eq!(wave, Some(32));
    assert_eq!(paired.lds_meetings, [0, 0], "one host wave: no meeting between halves");
    assert_eq!(emitted, paired);
}

#[test]
fn a_host_of_64_lane_waves_runs_the_console_wave_whole() {
    let (l, emitted, _, _) = lowered_and_emitted(&TWO_COUNTERS, false);
    assert!(!l.split_lds_atomics);
    assert_eq!(l.wave_size, Some(64));
    assert_eq!(emitted.expect("emitted").dxil, l.dxil, "the form as lowered");
}

#[test]
fn one_returning_lds_counter_keeps_the_split_form() {
    let body = [
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD880_0008,
        0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0307, // v_mov_b32 v0, v7
    ];
    let (l, emitted, _, _) = lowered_and_emitted(&body, true);
    assert!(!l.split_lds_atomics, "one counter: the halves cannot take two in different orders");
    assert_eq!(emitted.expect("emitted").dxil, l.dxil, "the split form as lowered");
}

/// Where the pairs fail, a 32-lane host refuses the program rather than run the race; a
/// 64-lane host keeps the form it chose; a refusal the caller retries with measured
/// descriptors passes through as it is.
#[test]
fn refused_pairs_refuse_the_program_only_on_a_32_lane_host() {
    // two shaders that differ: the console wave whole, and split
    let whole = lowered_and_emitted(&TWO_COUNTERS, false).1.expect("whole");
    let split = lowered_and_emitted(&TWO_COUNTERS, true).0.dxil;
    let shader = |n: u8| HostShader { dxil: if n == 1 { whole.dxil.clone() } else { split.clone() }, ..whole.clone() };
    assert_ne!(shader(1), shader(2));
    let other = || ShaderError::Unsupported { offset: 4, what: "lane pairs: a per-lane loop" };
    assert_eq!(paired_or_refused(Ok(shader(1)), None, 0x369c, true), Ok(shader(1)));
    assert_eq!(paired_or_refused(Ok(shader(1)), Some(Ok((shader(2), Some(32)))), 0x369c, true), Ok(shader(2)));
    assert_eq!(paired_or_refused(Ok(shader(1)), Some(Err(other())), 0x369c, false), Ok(shader(1)));
    match paired_or_refused(Ok(shader(1)), Some(Err(other())), 0x369c, true) {
        Err(ShaderError::Unsupported { what, .. }) => {
            assert!(what.contains("000000000000369c") && what.contains("a per-lane loop"), "{what}")
        }
        r => panic!("{r:?}"),
    }
    let wide = paired_or_refused(Ok(shader(1)), Some(Ok((shader(2), Some(64)))), 0x369c, true);
    assert!(matches!(wide, Err(ShaderError::Unsupported { .. })), "{wide:?}");
    let data = || ShaderError::Unsupported { offset: 9, what: lower::ONLY_DATA };
    assert_eq!(paired_or_refused(Ok(shader(1)), Some(Err(data())), 0x369c, true), Err(data()));
}
