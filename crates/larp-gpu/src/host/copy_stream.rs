//! Stream a single run directly when the input already proves its order and disjointness.

/// Destination and source identity, byte offsets, length and accounting class.
pub(super) type Info = (usize, usize, u64, u64, u64, usize);

pub(super) enum Runs {
    Direct(usize),
    Indexed(Vec<Vec<usize>>),
}

// If already in emission order and disjoint, the input itself is the sole run.
// The destination offset must still increase across source changes.
fn linear(n: usize, info: &impl Fn(usize) -> Info) -> bool {
    let mut prev = None;
    for i in 0..n {
        let (dst, src, at, _, len, _) = info(i);
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        if len == 0 || prev.is_some_and(|(d, s, e)| dst < d || (dst == d && (src < s || at < e))) {
            return false;
        }
        prev = Some((dst, src, end));
    }
    n != 0
}

pub(super) fn prepare(
    n: usize,
    info: impl Fn(usize) -> Info,
    fallback: impl FnOnce() -> Vec<Vec<usize>>,
) -> Runs {
    if linear(n, &info) {
        Runs::Direct(n)
    } else {
        Runs::Indexed(fallback())
    }
}

impl Runs {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Direct(_) => 1,
            Self::Indexed(r) => r.len(),
        }
    }
    pub(super) fn emit(
        &mut self,
        k: usize,
        info: impl Fn(usize) -> Info,
        batch: bool,
        copy: impl FnMut(usize, u64),
    ) {
        match self {
            Self::Direct(n) => send(0..*n, info, batch, copy),
            Self::Indexed(r) => emit(&mut r[k], info, batch, copy),
        }
    }
}

fn emit(
    run: &mut [usize],
    info: impl Fn(usize) -> Info,
    batch: bool,
    copy: impl FnMut(usize, u64),
) {
    if batch && run.len() > 2 {
        run.sort_unstable_by_key(|&i| {
            let c = info(i);
            (c.0, c.1, c.2)
        });
    }
    send(run.iter().copied(), info, batch, copy);
}

// Fold adjacent source and destination spans only within the same barrier
// interval and accounting class. Never read the next descriptor twice.
fn send(
    indices: impl Iterator<Item = usize>,
    info: impl Fn(usize) -> Info,
    batch: bool,
    mut copy: impl FnMut(usize, u64),
) {
    if !batch {
        for i in indices {
            copy(i, info(i).4)
        }
        return;
    }
    let mut it = indices;
    let Some(mut first) = it.next() else { return };
    let mut current = info(first);
    for i in it {
        let next = info(i);
        let (dst, src, at, off, len, class) = current;
        if (dst, src, class) == (next.0, next.1, next.5)
            && at.checked_add(len) == Some(next.2)
            && off.checked_add(len) == Some(next.3)
            && let Some(total) = len.checked_add(next.4)
        {
            current.4 = total;
        } else {
            copy(first, len);
            first = i;
            current = next;
        }
    }
    copy(first, current.4);
}

/// One input copy's place in its destination.
#[derive(Clone, Copy)]
struct Span {
    to: usize,
    at: u64,
    end: u64,
    i: u32,
}

/// A copy to emit, folded so far: the input copy it begins in, and its
/// [`Info`] with the length grown.
struct Fold(Option<(usize, u64, Info)>);

impl Fold {
    /// Bytes `[at, at + len)` of the destination, from input copy `i` (which
    /// is `c`): joined to the copy before where both go on where it ends.
    fn add(&mut self, i: usize, c: Info, at: u64, len: u64, copy: &mut impl FnMut(usize, u64, u64)) {
        let off = c.3 + (at - c.2);
        match &mut self.0 {
            Some((_, _, (dst, src, to, from, n, class)))
                if (*dst, *src, *class) == (c.0, c.1, c.5) && *to + *n == at && *from + *n == off =>
            {
                *n += len;
            }
            last => {
                if let Some((i, at, c)) = last.replace((i, at, (c.0, c.1, at, off, len, c.5))) {
                    copy(i, at, c.4);
                }
            }
        }
    }

    fn end(self, copy: &mut impl FnMut(usize, u64, u64)) {
        if let Some((i, at, c)) = self.0 {
            copy(i, at, c.4);
        }
    }
}

/// The room [`latest`] works in, kept by its thread between sends.
type Room = (Vec<Span>, std::collections::BinaryHeap<(u32, u64)>);

/// Calls `copy(i, at, len)` (input copy, destination offset, length) for
/// every byte the `n` copies write, once, from the last of them that writes
/// it: what running them in order leaves, as copies no two of which share a
/// byte, so in any order and with no barrier between them. By destination
/// and offset, joined where source and destination both go on.
///
/// One sort and one pass. It stands for a sort that looks for overlaps, a
/// tree of the bytes written since (`trim_core`), a second sort that proves
/// the outcome apart (`copy_runs_core`) and a third for the order
/// ([`emit`]): half of what `Host::copy_send_refs` took of the submitting
/// thread, 2 to 4 ms a frame at 6,000 copies a frame (driving, 25/12).
pub(super) fn latest(n: usize, info: impl Fn(usize) -> Info, mut copy: impl FnMut(usize, u64, u64)) {
    let mut fold = Fold(None);
    if linear(n, &info) {
        for i in 0..n {
            let c = info(i);
            fold.add(i, c, c.2, c.4, &mut copy);
        }
        return fold.end(&mut copy);
    }
    thread_local!(static ROOM: std::cell::Cell<Room> = const { std::cell::Cell::new((Vec::new(), std::collections::BinaryHeap::new())) });
    let (mut spans, mut over) = ROOM.take();
    spans.clear();
    over.clear();
    spans.extend((0..n).filter_map(|i| {
        let (to, _, at, _, len, _) = info(i);
        (len > 0).then(|| Span { to, at, end: at.saturating_add(len), i: i as u32 })
    }));
    spans.sort_unstable_by_key(|s| (s.to, s.at));
    let mut k = 0;
    while let Some(&s) = spans.get(k) {
        if spans.get(k + 1).is_none_or(|n| n.to != s.to || n.at >= s.end) {
            fold.add(s.i as usize, info(s.i as usize), s.at, s.end - s.at, &mut copy);
            k += 1;
            continue;
        }
        // Copies that meet: byte by byte the last taken of those over it.
        let mut pos = s.at;
        loop {
            while let Some(n) = spans.get(k).filter(|n| n.to == s.to && n.at <= pos) {
                over.push((n.i, n.end));
                k += 1;
            }
            while over.peek().is_some_and(|&(_, end)| end <= pos) {
                over.pop();
            }
            let Some(&(i, end)) = over.peek() else { break };
            let next = spans.get(k).filter(|n| n.to == s.to).map_or(end, |n| end.min(n.at));
            fold.add(i as usize, info(i as usize), pos, next - pos, &mut copy);
            pos = next;
        }
    }
    fold.end(&mut copy);
    // (A load's send may be of tens of thousands.)
    if spans.capacity() <= 1 << 15 {
        ROOM.set((spans, over));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`latest`] leaves each destination as the copies run in order do,
    /// writes no byte twice, and folds no less than the trimming, planning
    /// and sorting it stands for.
    #[test]
    fn latest_is_the_copies_in_order() {
        let mut seed = 77u64;
        let mut rand = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        for trial in 0..6000u64 {
            let n = (trial % 60) as usize;
            let (span, most) = [(64, 24), (400, 12), (64, 64), (2000, 40)][(trial / 60 % 4) as usize];
            let mut up = [0u64; 2];
            let v: Vec<Info> = (0..n)
                .map(|_| {
                    let (to, src, len) = (rand(3) as usize, rand(2) as usize, rand(most));
                    // Upload pieces cut one after another, now and then with a gap.
                    let off = up[src];
                    up[src] += len + if rand(3) == 0 { 16 } else { 0 };
                    (to, src, rand(span), off, len, rand(2) as usize)
                })
                .collect();
            let mut want = vec![vec![(9, 0); 2100]; 3];
            for c in &v {
                for k in 0..c.4 {
                    want[c.0][(c.2 + k) as usize] = (c.1, c.3 + k);
                }
            }
            let mut got = vec![vec![(9, 0); 2100]; 3];
            let mut calls = 0;
            latest(n, |i| v[i], |i, at, len| {
                calls += 1;
                let c = v[i];
                assert!(len > 0 && at >= c.2, "trial {trial}");
                for k in 0..len {
                    let byte = &mut got[c.0][(at + k) as usize];
                    assert_eq!(*byte, (9, 0), "trial {trial}: a byte written twice");
                    *byte = (c.1, c.3 + (at - c.2) + k);
                }
            });
            assert_eq!(got, want, "trial {trial}: {v:?}");
            // As before: trimmed, planned, sorted and folded.
            let pieces = super::super::trim_core(n, |i| (v[i].0, v[i].2, v[i].4)).unwrap_or_else(|| (0..n).map(|i| (i, v[i].2, v[i].4)).collect());
            let w: Vec<Info> = pieces.iter().filter(|p| p.2 > 0).map(|&(i, at, len)| (v[i].0, v[i].1, at, v[i].3 + at - v[i].2, len, v[i].5)).collect();
            let was: usize = sequence(&w, true, true).iter().map(Vec::len).sum();
            assert!(calls <= was, "trial {trial}: {calls} copies, {was} before");
        }
    }

    /// The planner's time on sends like the driving ones: 350 copies of 2 KB
    /// or so, one in 14 over another's bytes. `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn latest_timed() {
        for n in [40usize, 350, 3000] {
            let mut seed = 5u64;
            let mut rand = |m: u64| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) % m
            };
            let mut up = 0;
            let mut v: Vec<Info> = Vec::new();
            while v.len() < n {
                // A thread's few write-backs one after another, somewhere in the heap.
                let mut at = rand(180 << 20) & !255;
                for _ in 0..1 + rand(12) {
                    let len = 64 + rand(4000);
                    v.push((1, 2 + (up >> 22) as usize, at, up & 0x3fffff, len, 0));
                    up += len.next_multiple_of(16);
                    at += len + [16, 48, 700, 0][rand(4) as usize];
                    if rand(14) == 0 {
                        at -= len / 2;
                    }
                }
            }
            let n = v.len();
            let rounds = 400_000 / n;
            let (mut a, mut b) = (0usize, 0usize);
            let t = std::time::Instant::now();
            for _ in 0..rounds {
                let pieces = super::super::trim_core(n, |i| (v[i].0, v[i].2, v[i].4)).unwrap_or_else(|| (0..n).map(|i| (i, v[i].2, v[i].4)).collect());
                let w: Vec<Info> = pieces.iter().map(|&(i, at, len)| (v[i].0, v[i].1, at, v[i].3 + at - v[i].2, len, v[i].5)).collect();
                let mut runs = prepare(w.len(), |i| w[i], || super::super::copy_runs_core(w.len(), |i| (w[i].0, w[i].2, w[i].4)));
                for k in 0..runs.len() {
                    runs.emit(k, |i| w[i], true, |i, len| a += std::hint::black_box(i ^ len as usize) & 1 | 2);
                }
            }
            let old = t.elapsed();
            let t = std::time::Instant::now();
            for _ in 0..rounds {
                latest(n, |i| v[i], |i, at, len| b += std::hint::black_box(i ^ (at ^ len) as usize) & 1 | 2);
            }
            let new = t.elapsed();
            let us = |d: std::time::Duration| d.as_secs_f64() * 1e6 / rounds as f64;
            println!("{n} copies: before {:.1} us, now {:.1} us a send ({a} {b})", us(old), us(new));
        }
    }

    fn sequence(v: &[Info], fast: bool, batch: bool) -> Vec<Vec<(usize, u64)>> {
        let fallback = || super::super::copy_runs_core(v.len(), |i| (v[i].0, v[i].2, v[i].4));
        let mut p = if fast {
            prepare(v.len(), |i| v[i], fallback)
        } else {
            Runs::Indexed(fallback())
        };
        (0..p.len())
            .map(|k| {
                let mut ops = vec![];
                p.emit(k, |i| v[i], batch, |i, n| ops.push((i, n)));
                ops
            })
            .collect()
    }

    #[test]
    fn direct_only_for_disjoint_writes_in_emission_order() {
        let mut v = vec![
            (1, 1, 0, 0, 4, 0),
            (1, 1, 4, 4, 4, 0),
            (1, 1, 8, 8, 4, 1),
            (2, 1, 0, 0, 4, 0),
        ];
        assert!(linear(v.len(), &|i| v[i]));
        assert_eq!(sequence(&v, true, true), [vec![(0, 8), (2, 4), (3, 4)]]);
        assert_eq!(sequence(&v, true, false), sequence(&v, false, false));
        for bad in [
            (1, 1, 3, 4, 4, 0),
            (1, 0, 4, 4, 4, 0),
            (0, 1, 4, 4, 4, 0),
            (1, 1, 4, 4, 0, 0),
            (1, 1, u64::MAX, 4, 4, 0),
        ] {
            v[1] = bad;
            assert!(!linear(v.len(), &|i| v[i]));
        }
        assert_eq!(prepare(0, |_| unreachable!(), Vec::new).len(), 0);
    }

    #[test]
    fn direct_and_indexed_emission_agree() {
        let mut seed = 391u64;
        for trial in 0..1200 {
            let mut v = vec![];
            for i in 0..trial % 97 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let d = (seed >> 60) as usize % 3;
                let pos = match trial % 4 {
                    0 => i * 8,
                    1 => ((seed >> 30) % 4) * 7,
                    2 => 0,
                    _ => (seed >> 31) % 48,
                };
                let len = if trial % 4 == 3 { 1 + seed % 20 } else { 7 };
                v.push((d, 2, pos, i * 32, len, i as usize % 2));
            }
            for batch in [false, true] {
                assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
            }
        }
    }

    #[test]
    fn direct_emission_preserves_order_and_source_gaps() {
        let mut v = Vec::new();
        for i in 0..512u64 {
            v.push((
                (i / 128) as usize,
                (i / 32) as usize,
                i * 4,
                i * 4 + i / 7,
                4,
                (i / 9) as usize % 2,
            ));
        }
        assert!(linear(v.len(), &|i| v[i]));
        for batch in [false, true] {
            assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
        }
        // A source change does not allow overlap in the same destination.
        v[32].2 = v[31].2;
        assert!(!linear(v.len(), &|i| v[i]));
    }
}
