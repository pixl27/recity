//! Ultra GI reflection ranges, adapted from aqu1nex (VODKA #533),
//! Nerr/larp-nerr f73e22b and sov87's larp-rt-ultra.
//! Each frame reset computes reciprocals of the three range lengths.
//! The unused Ultra preset ships with three zero denominators.
//!
//! The same table says at which levels reflections are traced on half the grid. Full-detail
//! reflections (`full_reflections`) take that one choice of Ultra's for the levels below it:
//! no other cost of Ultra's, no code of the title's and no shader changed. The switches were
//! found by Beer and came by way of larp-more-better and @freyandere (VODKA #5090).

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const TABLE: usize = 0x06b4_d760;
const ROW: usize = 0x100;
const SIZE: usize = ROW * 4;
const RANGES: [usize; 3] = [0x80, 0x90, 0xa0];
const SHIPPED: [[f32; 4]; 4] = [
    [0.5, 1.0, 0.5, 0.5],
    [0.75, 1.0, 0.75, 0.75],
    [0.0, 0.25, 0.0, 0.0],
    [1.0; 4],
];

/// Validate all twelve entries before changing the copy. Use the
/// console's Medium ranges without touching Ultra's resolution or ray count.
fn repair(table: &mut [u8]) -> bool {
    if table.len() != SIZE {
        return false;
    }
    for (row, expected) in SHIPPED.iter().enumerate() {
        for range in RANGES {
            for (word, value) in expected.iter().enumerate() {
                let at = row * ROW + range + word * 4;
                if table[at..at + 4] != value.to_le_bytes() {
                    return false;
                }
            }
        }
    }
    for range in RANGES {
        let start = ROW + range;
        table.copy_within(start..start + 16, 3 * ROW + range);
    }
    true
}

/// Gives the Ultra preset of the title mapped at `base` the ranges it ships without, and full
/// detail reflections where asked. Call before the title runs.
///
/// # Safety
/// `base` is the title's mapped image with the hash `hash`; none of its threads runs yet.
pub unsafe fn install(hash: &str, base: usize) {
    if hash != BUILD {
        return;
    }
    let start = base + TABLE;
    // SAFETY: the table is in the image, by contract; nothing writes it.
    let shipped = unsafe { std::slice::from_raw_parts(start as *const u8, SIZE) };
    let mut table = shipped.to_vec();
    if repair(&mut table) {
        let done = RANGES.iter().try_for_each(|range| {
            let at = 3 * ROW + range;
            let was = shipped[at..at + 16].to_vec();
            // SAFETY: sixteen bytes of the table above.
            unsafe { larp_loader::patch(start + at, &was, &table[at..at + 16]) }
        });
        match done {
            Ok(()) => tracing::info!("reflections: Ultra global illumination has its ranges"),
            Err(e) => tracing::warn!("reflections: Ultra's ranges not set: {e}"),
        }
    } else {
        tracing::warn!("reflections: unrecognized Ultra table, left as it is");
    }
    // SAFETY: forwarded from the caller.
    unsafe { full_reflections(base) };
}

/// A level's three switches for the half grid, one for each kind of surface.
const HALF_GRID: usize = 0x20;
const HALF: [u8; 12] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const FULL: [u8; 12] = [0; 12];

/// The places in `table` to write [`FULL`] over [`HALF`]: every level below Ultra. None if a
/// level is not as shipped.
fn half_grids(table: &[u8]) -> Option<[usize; 3]> {
    let at = |row: usize| row * ROW + HALF_GRID;
    let is = |row: usize, grid: [u8; 12]| table.get(at(row)..at(row) + grid.len()) == Some(&grid[..]);
    ((0..3).all(|row| is(row, HALF)) && is(3, FULL)).then_some([at(0), at(1), at(2)])
}

/// Has reflections traced on the full grid at every level, if the option asks
/// (`LARP_FULL_REFLECTIONS=1`; off unless asked, it costs card time) and the title is the one
/// we know.
///
/// # Safety
/// `base` is the title's mapped image with the hash `hash`; none of its threads runs yet.
unsafe fn full_reflections(base: usize) {
    if std::env::var("LARP_FULL_REFLECTIONS").as_deref().map(str::trim) != Ok("1") {
        return;
    }
    let start = base + TABLE;
    // SAFETY: the table is in the image, by contract; nothing writes it.
    let places = half_grids(unsafe { std::slice::from_raw_parts(start as *const u8, SIZE) });
    let Some(places) = places else {
        tracing::warn!("reflections: unrecognized quality table, left as it is");
        return;
    };
    // One level alone may change: each is whole by itself.
    // SAFETY: as above.
    match places.iter().try_for_each(|at| unsafe { larp_loader::patch(start + at, &HALF, &FULL) }) {
        Ok(()) => tracing::info!("reflections: full detail at every quality level"),
        Err(e) => tracing::warn!("reflections: full detail not set at every level: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_detail_changes_only_the_half_grids_below_ultra() {
        let mut table = fixture();
        assert_eq!(half_grids(&table), None, "not as shipped");
        for row in 0..4 {
            let at = row * ROW + HALF_GRID;
            table[at..at + 12].copy_from_slice(if row < 3 { &HALF } else { &FULL });
        }
        assert_eq!(half_grids(&table), Some([0x20, 0x120, 0x220]));
        assert_eq!(half_grids(&table[..SIZE - ROW]), None);
        for row in 0..4 {
            let mut other = table;
            other[row * ROW + HALF_GRID + 4] ^= 1;
            assert_eq!(half_grids(&other), None, "level {row}");
        }
        // The ranges repaired above are elsewhere, in either order.
        assert!(repair(&mut table));
        assert_eq!(half_grids(&table), Some([0x20, 0x120, 0x220]));
    }

    fn fixture() -> [u8; SIZE] {
        let mut table = [0xa5; SIZE];
        for (row, values) in SHIPPED.iter().enumerate() {
            for range in RANGES {
                for (word, value) in values.iter().enumerate() {
                    let at = row * ROW + range + word * 4;
                    table[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        table
    }

    #[test]
    fn only_the_three_empty_ultra_ranges_change() {
        let mut table = fixture();
        let old = table;
        assert!(repair(&mut table));
        for offset in 0..SIZE {
            let expected = if (0x380..0x3b0).contains(&offset) {
                old[offset - 2 * ROW]
            } else {
                old[offset]
            };
            assert_eq!(table[offset], expected);
        }
        for range in RANGES {
            let at = 3 * ROW + range;
            let read = |i: usize| f32::from_le_bytes(table[i..i + 4].try_into().unwrap());
            assert_eq!((read(at + 4) - read(at)).recip(), 4.0);
        }
        let repaired = table;
        assert!(!repair(&mut table));
        assert_eq!(table, repaired);
    }

    #[test]
    fn unexpected_or_truncated_tables_remain_intact() {
        let mut table = fixture();
        assert!(!repair(&mut table[..SIZE - 1]));
        assert_eq!(table, fixture());
        for row in 0..4 {
            for range in RANGES {
                let mut table = fixture();
                table[row * ROW + range + 15] ^= 0x80;
                let before = table;
                assert!(!repair(&mut table));
                assert_eq!(table, before);
            }
        }
    }
}
