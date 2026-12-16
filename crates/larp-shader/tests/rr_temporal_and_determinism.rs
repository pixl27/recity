//! Stage 2 regression tests for:
//! 1. `1aa247ed3653b616` deterministic wave32 NVIDIA translation (`20x` repeats -> identical BLAKE3 + bytes).
//! 2. `cap_rt_temporal_resolve` on genuine `71883e40620a567a` (gate-off and gate-on/unset byte-identical,
//!    `cap = 0.5` weight-clamped, `cap = 0.0` raw bypass; spatial bypass at `0` only;
//!    `34992f2b65a789a5` untouched).

use std::path::PathBuf;
use std::process::Command;

fn corpus_dir() -> PathBuf {
    std::env::var_os("LARP_CORPUS_DXBC_DIR").map_or_else(|| PathBuf::from("fixtures/dxbc"), PathBuf::from)
}
const DET_HASH: &str = "1aa247ed3653b616";
const RESOLVE_OPAQUE: &str = "71883e40620a567a";
const RESOLVE_ALPHA: &str = "34992f2b65a789a5";
const SPATIAL_STD: &str = "63381c3250b287fa";
const SPATIAL_FULL: &str = "ff6fdf23ce0b9048";

fn set_w32nv_host() {
    larp_shader::emit::set_host_native_16bit(true);
    larp_shader::emit::set_host_nvidia_windows(true);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(1_000_000 - (2 + (1 << 17) + (1 << 18)));
}

#[test]
fn shader_1aa247ed3653b616_is_deterministic_20x_on_wave32_nvidia() {
    let path = corpus_dir().join(format!("{DET_HASH}.dxbc"));
    if !path.is_file() {
        eprintln!("skipping corpus determinism check: {} missing", path.display());
        return;
    }
    set_w32nv_host();
    let bytes = std::fs::read(&path).unwrap();
    let first = larp_shader::emit::translate(&bytes).unwrap();
    let first_hash = blake3::hash(&first.dxil).to_hex().to_string();
    for run in 1..20 {
        let next = larp_shader::emit::translate(&bytes).unwrap();
        let next_hash = blake3::hash(&next.dxil).to_hex().to_string();
        assert_eq!(
            next_hash, first_hash,
            "non-deterministic DXIL on {DET_HASH} at repeat {run}"
        );
        assert_eq!(next.dxil, first.dxil);
    }
}

#[test]
fn rr_temporal_resolve_cap_and_spatial_bypass_behave_on_corpus_targets() {
    if std::env::var_os("LARP_RR_TEST_CHILD").is_some() {
        set_w32nv_host();
        if std::env::var("LARP_RR_TEST_GATE").as_deref() == Ok("1") {
            assert!(larp_shader::emit::latch_rr_shader_gate(true));
        }
        let dump_dir = std::env::var_os("LARP_RR_TEST_DUMP").map(std::path::PathBuf::from);
        for name in [RESOLVE_OPAQUE, RESOLVE_ALPHA, SPATIAL_STD, SPATIAL_FULL] {
            let bytes = std::fs::read(corpus_dir().join(format!("{name}.dxbc"))).unwrap();
            let out = larp_shader::emit::translate(&bytes).unwrap();
            let digest = blake3::hash(&out.dxil).to_hex().to_string();
            if let Some(dir) = &dump_dir
                && name == RESOLVE_OPAQUE
            {
                std::fs::write(dir.join(format!("{name}.dxil")), &out.dxil).unwrap();
            }
            println!("ROW {name} {} {digest}", out.dxil.len());
        }
        return;
    }

    if !corpus_dir().join(format!("{RESOLVE_OPAQUE}.dxbc")).is_file() {
        eprintln!("skipping corpus RR check: {} missing", corpus_dir().display());
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("larp_rr_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    let run_arm = |tag: &str, gate: bool, blend: Option<&str>| -> std::collections::BTreeMap<String, (usize, String)> {
        let arm_dir = tmp_dir.join(tag);
        let _ = std::fs::create_dir_all(&arm_dir);
        let exe = std::env::current_exe().unwrap();
        let mut cmd = Command::new(exe);
        cmd.arg("--exact")
            .arg("rr_temporal_resolve_cap_and_spatial_bypass_behave_on_corpus_targets")
            .arg("--nocapture")
            .env("LARP_RR_TEST_CHILD", "1")
            .env("LARP_RR_TEST_GATE", if gate { "1" } else { "0" })
            .env("LARP_RR_TEST_DUMP", &arm_dir)
            .env_remove("LARP_RR_RT_BLEND");
        if let Some(val) = blend {
            cmd.env("LARP_RR_RT_BLEND", val);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "child failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        let mut map = std::collections::BTreeMap::new();
        for line in stdout.lines() {
            if let Some(rest) = line.strip_prefix("ROW ") {
                let parts: Vec<_> = rest.split_whitespace().collect();
                assert_eq!(parts.len(), 3);
                map.insert(parts[0].to_owned(), (parts[1].parse().unwrap(), parts[2].to_owned()));
            }
        }
        assert_eq!(map.len(), 4);
        map
    };

    let unset = run_arm("unset", false, None);
    let rr_unset = run_arm("rr_unset", true, None);
    let gateoff_05 = run_arm("gateoff_05", false, Some("0.5"));
    let gateoff_0 = run_arm("gateoff_0", false, Some("0"));
    let rr_05 = run_arm("rr_05", true, Some("0.5"));
    let rr_0 = run_arm("rr_0", true, Some("0"));

    // Gate off or blend unset: byte-identical DXIL across all 4 targets.
    assert_eq!(rr_unset, unset, "gate-on with LARP_RR_RT_BLEND unset must be byte-identical");
    assert_eq!(gateoff_05, unset, "gate-off blend=0.5 must be byte-identical to unset");
    assert_eq!(gateoff_0, unset, "gate-off blend=0 must be byte-identical to unset");

    // cap = 0.5: 71883e40620a567a changes (weight clamp), all other 3 stay byte-identical.
    assert_ne!(rr_05[RESOLVE_OPAQUE], unset[RESOLVE_OPAQUE], "cap=0.5 must modify 71883e40620a567a");
    assert_eq!(rr_05[RESOLVE_ALPHA], unset[RESOLVE_ALPHA], "cap=0.5 must not modify 34992f2b65a789a5");
    assert_eq!(rr_05[SPATIAL_STD], unset[SPATIAL_STD], "cap=0.5 must not trigger spatial bypass");
    assert_eq!(rr_05[SPATIAL_FULL], unset[SPATIAL_FULL], "cap=0.5 must not trigger spatial bypass");

    // cap = 0.0: 71883e40620a567a raw bypass, both spatial filters fire bypass, 34992f2b65a789a5 untouched.
    assert_ne!(rr_0[RESOLVE_OPAQUE], unset[RESOLVE_OPAQUE], "cap=0 must modify 71883e40620a567a");
    assert_ne!(rr_0[RESOLVE_OPAQUE], rr_05[RESOLVE_OPAQUE], "cap=0 must differ from cap=0.5");
    assert!(
        rr_0[RESOLVE_OPAQUE].0 < unset[RESOLVE_OPAQUE].0,
        "cap=0 raw bypass should shrink 71883e40620a567a DXIL via dead history removal"
    );
    assert_eq!(rr_0[RESOLVE_ALPHA], unset[RESOLVE_ALPHA], "cap=0 must not modify 34992f2b65a789a5");
    assert_ne!(rr_0[SPATIAL_STD], unset[SPATIAL_STD], "cap=0 must bypass 63381c3250b287fa");
    assert_ne!(rr_0[SPATIAL_FULL], unset[SPATIAL_FULL], "cap=0 must bypass ff6fdf23ce0b9048");

    // Structural IR check when DXC_6_10 is available: verify FMin(weight, 0.5) appears in cap=0.5
    // and disappears in unset, and that both pass dxv when available.
    if let Ok(dxc) = std::env::var("DXC_6_10") {
        let dump = |tag: &str| {
            let p = tmp_dir.join(tag).join(format!("{RESOLVE_OPAQUE}.dxil"));
            let out = Command::new(&dxc).arg("-dumpbin").arg(&p).output().unwrap();
            assert!(out.status.success(), "dxc -dumpbin failed for {tag}");
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        let ll_unset = dump("unset");
        let ll_05 = dump("rr_05");
        let ll_0 = dump("rr_0");

        let collect_fsub_rhs = |ll: &str| -> std::collections::HashMap<String, String> {
            ll.lines()
                .filter(|l| l.contains("= fsub "))
                .filter_map(|l| {
                    let (lhs, rhs) = l.split_once('=')?;
                    let after_float = rhs.split_once(" float ")?.1;
                    let (_hist, curr) = after_float.split_once(',')?;
                    let curr_tok = curr.split(';').next()?.trim();
                    Some((lhs.trim().to_owned(), curr_tok.to_owned()))
                })
                .collect()
        };
        let parse_fmad_args = |l: &str| -> Option<(String, String, String)> {
            let args = l.split("dx.op.tertiary.f32(i32 46,").nth(1)?;
            let args = args.split(')').next()?;
            let parts: Vec<&str> = args.split(',').collect();
            if parts.len() < 3 {
                return None;
            }
            let diff_tok = parts[0].trim().strip_prefix("float ")?.trim().to_owned();
            let weight_tok = parts[1].trim().strip_prefix("float ")?.trim().to_owned();
            let addend_tok = parts[2].trim().strip_prefix("float ")?.trim().to_owned();
            Some((diff_tok, weight_tok, addend_tok))
        };
        let count_lerp_fmads = |ll: &str| -> usize {
            let fsub_rhs = collect_fsub_rhs(ll);
            ll.lines()
                .filter_map(parse_fmad_args)
                .filter(|(diff, _w, addend)| fsub_rhs.get(diff).map(String::as_str) == Some(addend.as_str()))
                .count()
        };
        let find_lerp_clamps = |ll: &str| -> Vec<(String, usize)> {
            let fsub_rhs = collect_fsub_rhs(ll);
            let fmin_05: Vec<String> = ll
                .lines()
                .filter(|l| l.contains("dx.op.binary.f32(i32 36,") && l.contains("float 5.000000e-01)"))
                .filter_map(|l| l.trim().split('=').next().map(|v| v.trim().to_owned()))
                .collect();
            fmin_05
                .into_iter()
                .filter_map(|ssa| {
                    let n = ll
                        .lines()
                        .filter_map(parse_fmad_args)
                        .filter(|(diff, weight, addend)| {
                            weight == &ssa && fsub_rhs.get(diff).map(String::as_str) == Some(addend.as_str())
                        })
                        .count();
                    (n > 0).then_some((ssa, n))
                })
                .collect()
        };

        let unset_fmin_05 = ll_unset
            .lines()
            .filter(|l| l.contains("dx.op.binary.f32(i32 36,") && l.contains("float 5.000000e-01)"))
            .count();
        let rr05_fmin_05 = ll_05
            .lines()
            .filter(|l| l.contains("dx.op.binary.f32(i32 36,") && l.contains("float 5.000000e-01)"))
            .count();
        assert_eq!(
            rr05_fmin_05,
            unset_fmin_05 + 1,
            "cap=0.5 must insert exactly one shared FMin(weight, 0.5) clamp in 71883e40620a567a"
        );
        assert!(
            find_lerp_clamps(&ll_unset).is_empty(),
            "unset 71883e40620a567a must not have an FMin(0.5) feeding lerp FMads"
        );
        let clamps_05 = find_lerp_clamps(&ll_05);
        assert_eq!(
            clamps_05.len(),
            1,
            "cap=0.5 must have exactly one FMin(weight, 0.5) feeding fsub-lerp FMads: {clamps_05:?}"
        );
        assert_eq!(
            clamps_05[0].1, 3,
            "shared FMin(weight, 0.5) ({}) must feed all 3 RGB temporal resolve FMads",
            clamps_05[0].0
        );

        let count_fsub_fmads = |ll: &str| -> usize {
            let fsub_rhs = collect_fsub_rhs(ll);
            ll.lines()
                .filter_map(parse_fmad_args)
                .filter(|(diff, _w, _addend)| fsub_rhs.contains_key(diff))
                .count()
        };
        let lerp_fmads_unset = count_lerp_fmads(&ll_unset);
        let lerp_fmads_0 = count_lerp_fmads(&ll_0);
        assert!(
            lerp_fmads_0 + 3 <= lerp_fmads_unset,
            "cap=0 raw bypass must eliminate at least 3 RGB lerp FMads (unset={lerp_fmads_unset}, cap0={lerp_fmads_0})"
        );
        let fsub_fmads_unset = count_fsub_fmads(&ll_unset);
        let fsub_fmads_0 = count_fsub_fmads(&ll_0);
        assert!(
            fsub_fmads_0 + 3 <= fsub_fmads_unset,
            "cap=0 raw bypass must also reduce total fsub-fed FMads by at least 3 (unset={fsub_fmads_unset}, cap0={fsub_fmads_0})"
        );

        // Validate unset, cap=0.5, and cap=0 outputs with dxv (mandatory when DXC_6_10 is configured).
        let dxv_bin = std::path::PathBuf::from(&dxc)
            .parent()
            .map(|p| p.join("dxv"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| std::path::PathBuf::from("dxv"));
        for tag in ["unset", "rr_05", "rr_0"] {
            let p = tmp_dir.join(tag).join(format!("{RESOLVE_OPAQUE}.dxil"));
            let out = Command::new(&dxv_bin)
                .arg(&p)
                .output()
                .unwrap_or_else(|e| panic!("failed to run dxv ({:?}) for {tag}: {e}", dxv_bin));
            assert!(
                out.status.success()
                    && String::from_utf8_lossy(&out.stdout).contains("Validation succeeded"),
                "dxv failed for {tag}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
