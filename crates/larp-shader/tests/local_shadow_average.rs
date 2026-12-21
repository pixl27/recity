//! The two RT local shadow replacements (`shaders/replace/b1eb5db361c10621.compute.hlsl` and
//! `c07823591d4c66c0.compute.hlsl`) pack the average of their nine samples, not their sum:
//! each lane adds its own partial sum to the one the exchange brings and scales the total by
//! 1/9 before the value is packed (vodka v0.9.0-rc.3 951bb6655).
//!
//! In `tests/`, outside the translator's sources, so it keys no kept translation.

use std::path::Path;

/// Each replacement, the variable holding the nine-sample total, and the two terms it adds.
const SITES: [(&str, &str, &str, &str); 2] = [
    ("b1eb5db361c10621", "_5347", "_5309", "_5303"),
    ("c07823591d4c66c0", "_5349", "_5311", "_5305"),
];

fn replacement(hash: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../shaders/replace/{hash}.compute.hlsl"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn local_shadow_replacements_pack_the_average_of_their_nine_samples() {
    for (hash, total, exchanged, own) in SITES {
        let text = replacement(hash);
        let head = format!("precise float {total} = ");
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| l.starts_with(&head)).collect();
        assert_eq!(
            lines,
            [format!("{head}(asfloat({exchanged}) + asfloat({own})) * (1.0f / 9.0f);")],
            "{hash}"
        );
        // The plain sum must not come back on another line either.
        let sum = format!("= asfloat({exchanged}) + asfloat({own});");
        assert!(!text.contains(&sum), "{hash}: the nine samples are packed unscaled");
    }
}

#[test]
fn nine_equal_samples_average_to_the_sample() {
    // The packed value stays in a single sample's range: nine samples of v give v, where the
    // plain sum would give 9v.
    for v in [0.0f32, 0.25, 0.5, 1.0] {
        let total: f32 = std::iter::repeat(v).take(9).sum();
        let average = total * (1.0f32 / 9.0f32);
        assert!((average - v).abs() <= f32::EPSILON, "{v}: {average}");
    }
    let mixed = [1.0f32, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let average = mixed.iter().sum::<f32>() * (1.0f32 / 9.0f32);
    assert!((average - 1.0 / 3.0).abs() <= f32::EPSILON, "{average}");
}
