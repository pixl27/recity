//! The 32-lane forms vodka v0.7.0 names by program hash (`WHOLE` entries `Rule::WaveWide` and
//! the idle-LDS guards of `IDLE_LDS_READS`), read from their data files as `emit::by_hash`
//! reads them (`include!`). vodka's two checks (`emit/widen_tests.rs` there, a file this tree
//! does not have).
//!
//! Here, not in `src/`: the data files are keyed per program (`emit::rules_for`), and a test
//! inside the crate's sources would change the key of every kept translation.

/// The names the entries of `WHOLE` give their rule by (`by_hash::Rule`, which is the
/// crate's own).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    WaveWide,
    LanePairs,
    ConsoleBranches,
    WaveWideMade,
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("../src/emit/by_hash/whole.rs");
const IDLE_LDS_READS: &[u64] = include!("../src/emit/by_hash/idle_lds_reads.rs");

/// Both constant-cost local-shadow passes need the full tile on a host of 32-lane waves
/// (VODKA #468): CS_RTConstantCostShadowsTileClassificationNormalCones and
/// CS_TraceShadowRays_ScreenSpaceOnlyFullRes. Only the screen-space trace has the guarded
/// read of LDS[0].
#[test]
fn local_shadow_tiles_use_wave_wide_with_the_trace_lds_guard() {
    for (hash, guard) in [(0x2620_6188_6907_2a85, false), (0xeb9a_057a_81d1_8c42, true)] {
        let rules: Vec<Rule> = WHOLE.iter().filter(|e| e.0 == hash).map(|e| e.1).collect();
        assert_eq!(rules, [Rule::WaveWide], "{hash:016x}");
        assert_eq!(IDLE_LDS_READS.contains(&hash), guard, "{hash:016x}");
    }
}

/// The screen-space reflections' ray pre-passes (CS_RayPrePass_Opaque_SSR and
/// CS_RayPrePass_Alpha) run as the console runs them, the two host waves exchanging (their
/// stripped form gave 4 x 4 stair-steps), and the four programs of that change keep one
/// idle-LDS guard each (TemporalResolve1_Alpha, CS_CalcRTClassificationListCounts).
#[test]
fn reflection_prepasses_keep_wave_exchange_and_guard_idle_reads() {
    for hash in [0x7168_dd78_1ca7_efb9, 0xd2b1_69b8_2f67_ec5b] {
        let rules: Vec<Rule> = WHOLE.iter().filter(|e| e.0 == hash).map(|e| e.1).collect();
        assert_eq!(rules, [Rule::WaveWide], "{hash:016x}");
    }
    for hash in [0x7168_dd78_1ca7_efb9, 0xd2b1_69b8_2f67_ec5b, 0x3499_2f2b_65a7_89a5, 0x6735_3810_417f_6c19] {
        assert_eq!(IDLE_LDS_READS.iter().filter(|&&v| v == hash).count(), 1, "{hash:016x}");
    }
}
