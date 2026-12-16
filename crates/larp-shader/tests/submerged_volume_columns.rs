//! Regression coverage for submerged transmission XY column ownership (IR rule for
//! `0x926c46bab3b86bd6`, replacing the former HLSL replacement).

use std::path::Path;

fn boundary(group: u32, pixels: u32, columns: u32) -> u32 {
    let group_uv = (1.0f32 / pixels as f32) * 8.0;
    let uv = (group as f32 * group_uv).clamp(0.0, 1.0);
    (uv * columns as f32 + 0.5).floor() as u32
}

fn ownership(pixels: u32, columns: u32) -> Vec<u32> {
    let mut owners = vec![0; columns as usize];
    // One extra group checks that all groups wholly beyond the edge are empty.
    for group in 0..=pixels.div_ceil(8) {
        for column in boundary(group, pixels, columns)..boundary(group + 1, pixels, columns) {
            owners[column as usize] += 1;
        }
    }
    owners
}

#[test]
fn a_matching_eight_pixel_grid_owns_one_column_per_group() {
    for group in 0..160 {
        assert_eq!(boundary(group, 1280, 160), group);
        assert_eq!(boundary(group + 1, 1280, 160), group + 1);
    }
}

#[test]
fn independently_scaled_axes_cover_each_column_once() {
    for (pixels, columns) in [
        (1279, 240), // Multiple columns in some groups, including the partial edge.
        (719, 48),   // Empty groups interleaved with nonempty groups.
        (1080, 135),
        (4095, 513),
        (1, 3),
    ] {
        assert!(ownership(pixels, columns).iter().all(|&count| count == 1));
    }
    assert_eq!((boundary(0, 16, 4), boundary(1, 16, 4)), (0, 2));
    assert_eq!((boundary(1, 16, 4), boundary(2, 16, 4)), (2, 4));
    assert_eq!(boundary(160, 1279, 240), 240);
    assert_eq!(boundary(161, 1279, 240), 240);
}

#[test]
fn submerged_volume_hash_uses_wave_wide_made_and_ir_column_partition() {
    let target = larp_shader::emit::submerged_volume_columns_hash();
    assert_eq!(target, 0x926c_46ba_b3b8_6bd6);
    let whole = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/emit/by_hash/whole.rs"),
    )
    .unwrap();
    let norm = whole.replace('_', "").to_ascii_lowercase();
    assert!(
        norm.contains("(0x926c46bab3b86bd6, rule::wavewidemade)"),
        "926c46bab3b86bd6 must be registered under Rule::WaveWideMade in whole.rs"
    );
}
