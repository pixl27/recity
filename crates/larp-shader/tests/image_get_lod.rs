//! The address VGPRs the decoder gives `image_get_lod` (vodka v0.7.0, `gfx10/fields.rs`
//! `image_addr_dwords`): a level query takes the spatial coordinates only, so a 1D or 2D
//! array's slice is not among its addresses. Other image opcodes keep theirs.
//!
//! Here, not in `src/`: the decoder is among the translator's sources, and a test added to it
//! would change the key of every kept translation.

use larp_shader::gfx10::{Fields, Operand, decode};

const S_ENDPGM: u32 = 0xBF81_0000;

/// MIMG `opcode` (7 bits) with `dim`, dmask 1, `a16`; `nsa` extra dwords after the two words.
fn mimg(opcode: u32, dim: u32, a16: bool, vaddr: u8, nsa: &[u32]) -> Vec<u32> {
    let w0 = 0x3C << 26 | opcode << 18 | 1 << 8 | dim << 3 | (nsa.len() as u32) << 1;
    let w1 = u32::from(a16) << 30 | 3 << 21 | 4 << 16 | u32::from(vaddr);
    let mut words = vec![w0, w1];
    words.extend_from_slice(nsa);
    words.push(S_ENDPGM);
    words
}

/// The address operands of the first instruction of `words`, and the offset of the second.
fn addresses(words: &[u32]) -> (Vec<Operand>, usize) {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = decode(&code).expect("decode");
    let Fields::Image { addr, .. } = decoded[0].fields(false) else {
        panic!("expected an image instruction")
    };
    (addr, decoded[1].offset)
}

const IMAGE_SAMPLE: u32 = 0x20;
const IMAGE_GET_LOD: u32 = 0x60;

/// The address dwords as the RDNA2 ISA lays them out for these opcodes (no offset, bias,
/// compare, derivative or LOD operand): the coordinates of `dim` (1D 1, 2D 2, 1D array 2,
/// 2D array 3), without the slice for a level query, two 16-bit ones to a dword under a16.
fn expected_dwords(opcode: u32, dim: u32, a16: bool) -> u8 {
    let (spatial, slice): (u8, u8) = match dim {
        0 => (1, 0),
        1 => (2, 0),
        4 => (1, 1),
        5 => (2, 1),
        _ => unreachable!(),
    };
    let coords = spatial + if opcode == IMAGE_GET_LOD { 0 } else { slice };
    if a16 { coords.div_ceil(2) } else { coords }
}

#[test]
fn a_level_query_of_an_array_reads_no_slice() {
    for opcode in [IMAGE_GET_LOD, IMAGE_SAMPLE] {
        for dim in [0, 1, 4, 5] {
            for a16 in [false, true] {
                let (addr, next) = addresses(&mimg(opcode, dim, a16, 7, &[]));
                let want = expected_dwords(opcode, dim, a16);
                assert_eq!(addr, [Operand::Vector { reg: 7, dwords: want }], "op {opcode:#x} dim {dim} a16 {a16}");
                assert_eq!(next, 8);
            }
        }
    }
}

/// With NSA (one VGPR per address, the rest in extra dwords), a 2D array's level query takes
/// two addresses and an array sample three: a phantom third address would be read from the
/// padding of the extra dword.
#[test]
fn an_nsa_level_query_of_a_2d_array_takes_two_addresses() {
    let (addr, next) = addresses(&mimg(IMAGE_GET_LOD, 5, false, 20, &[33]));
    assert_eq!(addr, [Operand::Vector { reg: 20, dwords: 1 }, Operand::Vector { reg: 33, dwords: 1 }]);
    assert_eq!(next, 12);
    let (addr, next) = addresses(&mimg(IMAGE_SAMPLE, 5, false, 20, &[40 << 8 | 33]));
    assert_eq!(
        addr,
        [
            Operand::Vector { reg: 20, dwords: 1 },
            Operand::Vector { reg: 33, dwords: 1 },
            Operand::Vector { reg: 40, dwords: 1 },
        ]
    );
    assert_eq!(next, 12);
}
