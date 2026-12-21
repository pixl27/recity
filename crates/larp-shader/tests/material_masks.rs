//! The material mask replacement (`shaders/replace/f0c91b4d2578f5bf.compute.hlsl`,
//! `CS_GenerateMaterialMasks`) decodes the G-buffer's specular colour as the title does:
//! the texel squared, times two less that square (`v_fma_f32 -x, x, 2.0` on the squared
//! value, per channel), not two less the texel itself.
//!
//! In `tests/`, outside the translator's sources, so it keys no kept translation.

use std::path::Path;

/// The replacement's lines that make `baseAlb`.
fn decode_lines(text: &str) -> Vec<&str> {
    text.lines().map(str::trim).filter(|l| l.starts_with("float3 specSq") || l.starts_with("float3 baseAlb")).collect()
}

#[test]
fn material_masks_decode_the_specular_from_its_square() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace/f0c91b4d2578f5bf.compute.hlsl");
    let text = std::fs::read_to_string(&path).expect("the material mask replacement");
    assert_eq!(
        decode_lines(&text),
        ["float3 specSq  = gbSpec.xyz * gbSpec.xyz;", "float3 baseAlb = specSq * (2.0f - specSq);"]
    );
    assert!(!text.contains("(2.0f - gbSpec"), "two less the unsquared texel is not the title's decode");
}

#[test]
fn the_decode_is_the_title_curve() {
    // x^2 (2 - x^2) at a few texels, against the old x^2 (2 - x): equal only at 0 and 1.
    let title = |x: f32| x * x * (2.0 - x * x);
    let old = |x: f32| x * x * (2.0 - x);
    assert_eq!((title(0.0), title(1.0)), (0.0, 1.0));
    assert_eq!(title(0.5), 0.4375);
    assert_eq!(old(0.5), 0.375);
    for x in [0.25f32, 0.5, 0.75] {
        assert!(title(x) > old(x), "{x}");
    }
}
