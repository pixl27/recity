//! The exchanges of a console wave64 program run as two host waves of 32 ([`Lower::exchange_values`]):
//! which bank of exchange dwords is free where, carried from IR block to IR block, and the
//! exchanges of one IR block made together. A child module of `lower`, split out of it to keep
//! that file under the asset policy's size limit.
//!
//! An exchange: each half stores its values to its dwords of a bank, the group meets, and both
//! load the two halves' dwords. The bank must not be written again before every thread has
//! loaded it. A thread loads a bank before the next group barrier it passes; the other half
//! passes that same barrier (in all-lane code the two halves pass the same barriers in the same
//! order, and lane-branch regions hold none), so any store made after it, by either half, comes
//! after the loads. So a bank is free again wherever a group barrier lies after its loads on
//! every way there: it is "pending" (`Lower::xpending`, a bit per bank) where some way from
//! its loads has passed none. That is followed through the program in the order the IR blocks
//! are lowered: a block starts with what is pending at the end of the blocks before it that are
//! lowered already, and a block that goes back to one lowered before it (a loop's back edge)
//! meets before its exit if anything is pending, so that what the earlier block was lowered
//! with stays true. Before, every IR block ended with a meeting if a bank was pending, and an
//! exchange in a block's exit (a wave-wide branch's) kept a second meeting of its own.
//!
//! Exchanges gathered: in the straight code of an IR block every lane runs, a first-lane read
//! or a whole-wave section's reduction over every lane stores this host wave's part to an open
//! exchange at once, and the group meets and both halves load only where a value it gives is
//! first read (an instruction reads it, or a lane guard or the block's branch is told by it),
//! where its bank has no room left (a bank holds [`width`] values), or at the end of the block
//! (with the exchange of a wave-wide branch there, if any). An exchange made where one is open
//! is gathered into it. The reductions of the later sections of a block over the same lanes,
//! whose inputs are lowered already, are taken with the first section's. Each host wave's part
//! (a DXIL wave operation over its lanes) is the same wherever it is taken in the straight code
//! of a block every lane runs: the same values (SSA), the same lanes running. A group barrier
//! met after the stores (the program's own, an LDS meeting) serves as the exchange's meeting.

#![allow(clippy::wildcard_imports)]

use super::*;
use crate::emit::wave::{Op, Shape};

/// The most values one exchange gives ([`width`]).
const WIDTH_MOST: u32 = 16;

/// The banks and the exchanges made ahead ([`Lower::xs`]).
#[derive(Default)]
pub(super) struct Exchanges {
    /// The values of one bank: two dwords each (`Lower::exchange_values`).
    pub(super) width: u32,
    /// Per IR block: the ways in (`LaneExit`s, which `Lower::exit` lowers).
    preds: Vec<Vec<usize>>,
    /// Per IR block once its lowering has started: the banks pending at its start.
    entry: Vec<Option<u8>>,
    /// Per IR block once lowered: the banks pending at its end.
    end: Vec<Option<u8>>,
    /// The exchange being gathered ([`Lower::defer`]).
    open: Option<Open>,
    /// The values its loads will give.
    waiting: HashSet<Value>,
    /// Section values taken ahead with an earlier section's ([`Lower::batch_sections`]).
    taken: HashSet<Value>,
    /// IR values proven identical across all 64 lanes of a console wave at every all-lane use
    /// ([`console_wave_uniform`]), used strictly to elide split-wave LDS meetings.
    pub(super) uniform: HashSet<Value>,
}

/// An exchange whose values are stored and whose loads wait until a value is needed
/// ([`Lower::defer`]).
struct Open {
    bank: u32,
    /// Its first dword.
    base: V,
    /// The values stored.
    used: u32,
    /// A group barrier has been passed since the stores.
    synced: bool,
    waits: Vec<Wait>,
}

/// What an [`Open`] exchange gives, from value `k` on.
enum Wait {
    /// A first-lane read writing `w`: (has a lane, value) a half, or the value alone.
    First { w: Value, k: u32, only_lo: bool },
    /// A wave reduction (this host wave's `r`) of (`op`, source, mask, identity) that section
    /// values `outs` are.
    Reduction { key: (Op, Value, Value, u32), r: V, k: u32, outs: Vec<Value> },
    /// A 64-bit float sum of (`lo`, `hi`, `mask`): section values of its low or high word.
    F64 { key: (Value, Value, Value), k: u32, outs: Vec<(Value, bool)> },
}

/// Conservative least-fixed-point console-wave uniformity proof scoped strictly to
/// Wave64-on-Wave32 LDS meeting elision.
///
/// Only marks an SSA value uniform when every lane (0..63) of the console wave is guaranteed to
/// hold the exact same bit pattern wherever it is defined:
/// - Program SGPR inputs (excluding EXEC).
/// - Plain SGPR ops, scalar memory loads, plain unguarded VALU ops (all read operands including
///   accumulator dst uniform; no DPP/SDWA/lane/swap/movrel/cmpx/mbcnt), and unguarded uniform
///   non-atomic buffer or explicit-LOD image loads in `all` blocks.
/// - Phis in `all` blocks whose predecessors are all in `all` and whose incoming args are uniform
///   (or the phi itself for a loop-invariant uniform value).
/// - Outputs of unguarded exchanged cross-wave ops (`v_readfirstlane_b32` outside `waterfall`,
///   `v_readlane_b32`, and whole-wave `Active`/`ActiveF64` reductions) in `all` blocks.
pub(super) fn console_wave_uniform(
    p: &Program,
    st: &Structured,
    all: &[bool],
    waterfall: &[Value],
) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let is_exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    let mut same: HashSet<Value> = HashSet::default();
    for &(reg, v) in &p.inputs {
        if matches!(reg, Reg::S(c) if c != EXEC && c != EXEC + 1) && !is_mask(v) {
            same.insert(v);
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let sections: Vec<HashMap<usize, crate::emit::wave::Section>> =
        (0..p.blocks.len()).map(|b| crate::emit::wave::sections(p, b)).collect();
    let in_section: Vec<HashSet<usize>> = sections
        .iter()
        .map(|secs| secs.iter().flat_map(|(&start, sec)| start + 1..sec.end).collect())
        .collect();
    let reads_uniform = |inst: &Inst, same: &HashSet<Value>| -> bool {
        inst.reads.iter().all(|&(r, v)| {
            if is_exec(r) {
                return true;
            }
            if is_mask(v) {
                return same.contains(&v);
            }
            same.contains(&v)
        })
    };
    loop {
        let before = same.len();
        for &b in &order {
            if !all.get(b).copied().unwrap_or(false) {
                continue;
            }
            let block = &p.blocks[b];
            let whole = !block.preds.is_empty()
                && block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
            if whole {
                for phi in &block.phis {
                    if !is_exec(phi.reg)
                        && !is_mask(phi.value)
                        && phi.args.iter().all(|&a| a == phi.value || same.contains(&a))
                        && phi.args.iter().any(|&a| a != phi.value)
                    {
                        same.insert(phi.value);
                    }
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let unguarded = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten().is_none();
                if in_section[b].contains(&i) {
                    if unguarded {
                        for sec in sections[b].values() {
                            for &(_, w) in &inst.writes {
                                if matches!(
                                    sec.shapes.get(&w),
                                    Some(Shape::K(_) | Shape::Active(..) | Shape::ActiveF64(..))
                                ) || matches!(sec.shapes.get(&w), Some(Shape::Value(src)) if same.contains(src))
                                {
                                    same.insert(w);
                                }
                            }
                        }
                    }
                    continue;
                }
                if !unguarded {
                    continue;
                }
                let name = inst.name();
                match &inst.fields {
                    Fields::Sop { .. } => {
                        let touches_mask = inst.writes.iter().any(|&(r, w)| is_exec(r) || is_mask(w))
                            || inst.reads.iter().any(|&(r, v)| is_exec(r) || is_mask(v))
                            || super::reads_mask_as_data(st, inst);
                        if !touches_mask && reads_uniform(inst, &same) {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    Fields::Smem { .. } => {
                        if !name.contains("atomic")
                            && !name.contains("store")
                            && !name.contains("time")
                            && reads_uniform(inst, &same)
                        {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    Fields::Valu(v) => {
                        let plain = v.dpp.is_none() && v.sdwa.is_none();
                        if plain && name == "v_readfirstlane_b32" {
                            for &(r, w) in &inst.writes {
                                if matches!(r, Reg::S(_)) && !is_exec(r) && !is_mask(w) && !waterfall.contains(&w) {
                                    same.insert(w);
                                }
                            }
                            continue;
                        }
                        if plain && name == "v_readlane_b32" {
                            for &(r, w) in &inst.writes {
                                if matches!(r, Reg::S(_)) && !is_exec(r) && !is_mask(w) && !waterfall.contains(&w) {
                                    same.insert(w);
                                }
                            }
                            continue;
                        }
                        if !plain
                            || name.starts_with("v_mbcnt")
                            || name.starts_with("v_cmpx")
                            || name.starts_with("v_div_fmas")
                            || name.contains("lane")
                            || name.starts_with("v_swap")
                            || name.starts_with("v_movrel")
                            || name.starts_with("v_permlane")
                        {
                            continue;
                        }
                        // Reject any instruction reading lane-state constants, attributes, or divergent masks.
                        let bad_const = v.src.iter().any(|op| {
                            matches!(
                                *op,
                                Operand::Scalar { code, .. } if matches!(code, 106 | 107 | 124 | 125 | 126 | 127)
                            ) || matches!(*op, Operand::Const(251..=254) | Operand::Attr { .. })
                        });
                        if !bad_const && reads_uniform(inst, &same) {
                            same.extend(inst.writes.iter().filter(|w| !is_exec(w.0) && !is_mask(w.1) && w.0 != Reg::Scc).map(|w| w.1));
                        }
                    }
                    Fields::Buffer { .. } => {
                        if name.starts_with("buffer_load")
                            && !name.contains("lds")
                            && !name.contains("atomic")
                            && reads_uniform(inst, &same)
                        {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    Fields::Image { .. } => {
                        if matches!(
                            name,
                            "image_load"
                                | "image_load_mip"
                                | "image_sample_lz"
                                | "image_sample_l"
                                | "image_sample_lz_o"
                                | "image_get_resinfo"
                        ) && reads_uniform(inst, &same)
                        {
                            same.extend(inst.writes.iter().map(|w| w.1));
                        }
                    }
                    _ => {}
                }
            }
        }
        if same.len() == before {
            break;
        }
    }
    same
}

impl Exchanges {
    pub(super) fn new(st: &Structured, width: u32) -> Self {
        let n = st.exits.len();
        let mut preds = vec![Vec::new(); n];
        for (b, exit) in st.exits.iter().enumerate() {
            for t in succ(*exit) {
                if t < n && !preds[t].contains(&b) {
                    preds[t].push(b);
                }
            }
        }
        Exchanges { width, preds, entry: vec![None; n], end: vec![None; n], ..Default::default() }
    }

    /// Whether the instruction `inst` reads a value an open exchange will give.
    pub(super) fn waits_for(&self, inst: &Inst) -> bool {
        self.open.is_some() && inst.reads.iter().any(|r| self.waiting.contains(&r.1))
    }

    /// Drops an exchange still open (where it cannot be made): whether there was one.
    pub(super) fn drop_open(&mut self) -> bool {
        self.waiting.clear();
        self.open.take().is_some()
    }

    /// Whether lanes chosen by `when` are told by a value an open exchange will give.
    pub(super) fn waits_for_bool(&self, bools: &crate::structure::Bools, when: Option<Bool>) -> bool {
        self.open.is_some()
            && when.is_some_and(|w| bools.support(w).into_iter().flat_map(crate::structure::Atom::values).any(|v| self.waiting.contains(&v)))
    }
}

fn succ(exit: LaneExit) -> Vec<usize> {
    match exit {
        LaneExit::Jump(t) => vec![t],
        LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
        LaneExit::End | LaneExit::Indirect => Vec::new(),
    }
}

/// The values a bank holds for a program whose console waves exchange through banks: enough
/// for the exchanges one IR block every lane runs may make together (two per whole-wave
/// section, two per first-lane read: an upper bound), a power of two from 2 (the one exchange
/// of two values that needs no more) to [`WIDTH_MOST`].
pub(super) fn width(p: &Program, all: &[bool]) -> u32 {
    let mut most = 0;
    for (b, block) in p.blocks.iter().enumerate() {
        if !all.get(b).copied().unwrap_or(false) {
            continue;
        }
        let firsts = block.insts.iter().filter(|i| i.name() == "v_readfirstlane_b32").count();
        let sections = if block.insts.iter().any(|i| i.name().starts_with("s_or_saveexec") || i.name().starts_with("s_nand_saveexec")) {
            crate::emit::wave::sections(p, b).len()
        } else {
            0
        };
        most = most.max(2 * (firsts + sections));
    }
    (most as u32).clamp(2, WIDTH_MOST).next_power_of_two()
}

impl Lower<'_> {
    /// At the start of IR block `b`: the banks pending are those pending at the end of the
    /// blocks before it lowered already. (A way in from a block lowered later is one back:
    /// that block meets before it leaves, [`Self::banks_leave`].)
    pub(super) fn banks_enter(&mut self, b: usize) {
        if !self.xbanks {
            return;
        }
        let pending = self.xs.preds.get(b).map_or(0, |ps| ps.iter().filter_map(|&q| self.xs.end[q]).fold(0, |a, e| a | e));
        self.xpending = pending;
        if let Some(e) = self.xs.entry.get_mut(b) {
            *e = Some(pending);
        }
    }

    /// Before the exit of IR block `b` (`wide_exit`: an exchange of its own decides it): where
    /// a way out goes back to a block lowered already (a loop's back edge), the group meets now
    /// if a bank is pending that was not pending where that block was lowered to be entered,
    /// and an exchange of the exit keeps its second meeting, so that the block is left with no
    /// more pending than that. Whether so (`xclosing`). (A loop with no exchange of its own so
    /// goes around with what was pending before it, and meets nowhere in it.)
    pub(super) fn banks_leave(&mut self, b: usize, wide_exit: bool) -> bool {
        if !self.xbanks {
            return true;
        }
        let back: Vec<u8> = succ(self.x.st.exits[b]).into_iter().filter_map(|t| self.xs.entry.get(t).copied().flatten()).collect();
        if back.iter().any(|&e| self.xpending & !e != 0) && !wide_exit {
            let c = self.cur;
            self.group_sync(c);
        }
        !back.is_empty()
    }

    /// After the exit of IR block `b`: what is pending at its end.
    pub(super) fn banks_left(&mut self, b: usize) {
        if self.xbanks
            && let Some(e) = self.xs.end.get_mut(b)
        {
            *e = Some(self.xpending);
        }
    }

    /// The first dword of the exchange dwords an exchange at `at` stores to
    /// ([`Self::exchange_values`]; `pair`: [`Self::exchange_pair`]), and the bank it leaves
    /// pending: `None` for one that keeps its second meeting. A bank not pending is taken; with
    /// both pending the group meets first. An exchange placed in an earlier DXIL block keeps
    /// both meetings and takes bank 0, meeting before its store too unless that block is the
    /// end of an IR block lowered with nothing pending there.
    pub(super) fn exchange_bank(&mut self, at: usize, pair: V) -> (V, Option<u32>) {
        if !self.xbanks {
            return (pair, None);
        }
        if at != self.cur {
            let b = self.ir_block(at);
            let pending = match self.xs.end.get(b).copied().flatten() {
                Some(e) if b != self.cur_ir && self.tail[b] == Some(at) => e,
                _ => 3,
            };
            if pending != 0 {
                self.group_sync(at);
            }
            return (pair, None);
        }
        let bank = self.free_bank();
        let k = self.s.m.i32(2 * self.xs.width * bank);
        let base = self.s.m.bin(at, Bin::Add, pair, k);
        (base, (!self.xclosing).then_some(bank))
    }

    /// A bank neither pending nor gathering an open exchange, where the lowering stands; the
    /// group meets first if there is none (which frees the pending ones).
    fn free_bank(&mut self) -> u32 {
        let open = self.xs.open.as_ref().map_or(0, |o| 1 << o.bank);
        let busy = self.xpending | open;
        if busy == 3 {
            let c = self.cur;
            self.group_sync(c);
        }
        let busy = self.xpending | open;
        if busy & 1 == 0 { 0 } else { 1 }
    }

    /// A group barrier has been passed where the lowering stands: no bank is pending, and an
    /// open exchange's stores are behind it.
    pub(super) fn met(&mut self) {
        self.xpending = 0;
        if let Some(o) = &mut self.xs.open {
            o.synced = true;
        }
    }

    /// After an exchange's loads at `at`: its bank pending, or the second meeting.
    pub(super) fn exchange_done(&mut self, at: usize, bank: Option<u32>) {
        match bank {
            Some(b) => self.xpending = 1 << b,
            None => self.group_sync(at),
        }
    }

    /// The input of a wave reduction in each lane: `src` where `mask` holds, `ident` elsewhere.
    pub(super) fn reduction_input(&mut self, src: Value, mask: Value, ident: u32) -> Result<V, Why> {
        let c = self.cur;
        let &m = self.x.st.masks.get(&mask).ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        Ok(self.s.m.select(c, on, x, id))
    }

    /// The DXIL wave operation of `op` (`prefix`: the prefix, inclusive or not) over this host
    /// wave's lanes of `x` (the lane's input, [`Self::reduction_input`]), as a float for a
    /// float operation.
    pub(super) fn host_reduction(&mut self, op: Op, x: V, prefix: Option<bool>) -> Result<V, Why> {
        let c = self.cur;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        Ok(match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(c, &format!("wavePrefixOp.{sfx}"), Attr::NoUnwind, ty, 121, &[arg, k0, k1]);
                if inclusive { self.s.m.bin(c, Bin::Add, r, arg) } else { r }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s.op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k, u])
            }
        })
    }

    /// What this host wave gives the other for a wave reduction ([`Self::host_reduction`]'s
    /// `r` of input `x`), as a dword: its result; for a prefix, its total.
    pub(super) fn reduction_gives(&mut self, op: Op, x: V, r: V, prefix: Option<bool>) -> V {
        let c = self.cur;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let r = match prefix {
            Some(_) => {
                let (ty, sfx) = if float { (self.s.t.f32, "f32") } else { (self.s.t.i32, "i32") };
                let arg = if float { self.as_float(x) } else { x };
                let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k0, ku])
            }
            None => r,
        };
        if float { self.as_int(r) } else { r }
    }

    /// The console wave's result of a wave reduction from this host wave's `r` and what the
    /// halves gave ([`Self::reduction_gives`]: the lower half's `lo`, the upper half's `hi`),
    /// as a float for a float operation: the upper half adds the lower half's total to its
    /// prefix; a reduction joins the two halves' results.
    pub(super) fn reduction_joins(&mut self, op: Op, r: V, prefix: Option<bool>, lo: V, hi: V) -> V {
        let c = self.cur;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
        if prefix.is_some() {
            let lo = back(self, lo);
            let cl = self.console_lane();
            let k32 = self.s.m.i32(32);
            let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
            let zero = if float { self.s.m.f32(0) } else { self.s.m.i32(0) };
            let add = self.s.m.select(c, upper, lo, zero);
            return self.s.m.bin(c, Bin::Add, r, add);
        }
        let (lo, hi) = (back(self, lo), back(self, hi));
        match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            _ => {
                // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                let code = match op {
                    Op::MaxF => 35,
                    Op::MinF => 36,
                    Op::MinU => 40,
                    Op::MaxU => 39,
                    Op::MinI => 38,
                    _ => 37,
                };
                let (ty, sfx) = if float { (self.s.t.f32, "f32") } else { (self.s.t.i32, "i32") };
                self.s.op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
            }
        }
    }

    /// This host wave's 64-bit float sum of `f64(lo, hi)` where `mask` holds (+0.0 elsewhere),
    /// as its low and high words.
    pub(super) fn f64_part(&mut self, lo: Value, hi: Value, mask: Value) -> Result<(V, V), Why> {
        let c = self.cur;
        let &m = self.x.st.masks.get(&mask).ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let lo = self.i32_of(lo)?;
        let hi = self.i32_of(hi)?;
        let z = self.s.m.i32(0);
        let lo = self.s.m.select(c, on, lo, z);
        let hi = self.s.m.select(c, on, hi, z);
        self.s.flags |= flags::WAVE_OPS | flags::DOUBLES;
        let f64t = self.s.m.double();
        let arg = self.s.op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo, hi]);
        let (k0, k0b) = (self.s.m.i8(0), self.s.m.i8(0));
        let sum = self.s.op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[arg, k0, k0b]);
        Ok(self.split_double(sum))
    }

    /// The low and high words of a double.
    fn split_double(&mut self, d: V) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let split_ty = self.s.m.named_struct("dx.types.splitdouble", vec![i32t, i32t]);
        let split = self.s.op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[d]);
        (self.s.m.extract(c, split, 0), self.s.m.extract(c, split, 1))
    }

    /// The console wave's 64-bit float sum from what the halves gave of [`Self::f64_part`]:
    /// (lower half's, upper half's) low words, then high words.
    pub(super) fn f64_joins(&mut self, (lo0, lo1): (V, V), (hi0, hi1): (V, V)) -> (V, V) {
        let c = self.cur;
        let f64t = self.s.m.double();
        let d0 = self.s.op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo0, hi0]);
        let d1 = self.s.op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo1, hi1]);
        let total = self.s.m.bin(c, Bin::Add, d0, d1);
        self.split_double(total)
    }

    /// Whether values can be given by an exchange gathered from here on in IR block `b`
    /// ([`Self::defer`]): two host waves that exchange through banks, a block every lane runs,
    /// its straight code (no span open, no value of scalars being evaluated), and no wave that
    /// may be gone and leave (a stripped form's).
    fn ahead(&self, b: usize) -> bool {
        self.xbanks
            && self.exchange.as_ref().is_some_and(|e| !e.1)
            && !self.local
            && self.mask_data == MaskData::Console
            && self.all_lanes(b)
            && self.span.is_none()
            && !self.unguarded
            && self.left.is_empty()
    }

    /// Whether `v` is lowered already, as a dword.
    fn stands(&self, v: Value) -> bool {
        matches!(self.vals.get(&v), Some(Val::I32(_)))
    }

    /// Stores `gives` (this host wave's values) to the open exchange, opening one in a free
    /// bank if there is none or it has no room: the first of their slots there. The group
    /// meets and both halves load them when a value they give is needed ([`Self::flush`]).
    fn defer(&mut self, gives: &[V]) -> u32 {
        let n = gives.len() as u32;
        if self.xs.open.as_ref().is_some_and(|o| o.used + n > self.xs.width) {
            self.flush();
        }
        let c = self.cur;
        if self.xs.open.is_none() {
            let slot = self.exchange.as_ref().map_or(0, |e| e.0);
            let pair = self.exchange_pair(slot);
            let bank = self.free_bank();
            let k = self.s.m.i32(2 * self.xs.width * bank);
            let base = self.s.m.bin(c, Bin::Add, pair, k);
            self.xs.open = Some(Open { bank, base, used: 0, synced: false, waits: Vec::new() });
        }
        let (base, first) = self.xs.open.as_ref().map(|o| (o.base, o.used)).expect("opened");
        self.store_halves(base, first, gives);
        if let Some(o) = &mut self.xs.open {
            o.used += n;
            o.synced = false;
        }
        first
    }

    /// Each half stores `gives` to its dwords of the slots from `first` on of the bank at `base`.
    fn store_halves(&mut self, base: V, first: u32, gives: &[V]) {
        let c = self.cur;
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(c, Bin::LShr, cl, five);
        let lds = self.s.lds();
        for (k, &m) in gives.iter().enumerate() {
            let kk = self.s.m.i32(2 * (first + k as u32));
            let at = self.s.m.bin(c, Bin::Add, base, kk);
            let index = self.s.m.bin(c, Bin::Add, at, half);
            let ptr = self.s.m.element(c, lds, index);
            self.s.m.store(c, ptr, m);
        }
    }

    /// The open exchange made: with `extra` stored after its values (an exchange made where it
    /// is open, [`Self::exchange_values`]), the group meets unless it has since the stores, both
    /// halves load every slot, and the values it gives are made; what `extra` gives back.
    pub(super) fn flush_with(&mut self, extra: &[V]) -> Vec<(V, V)> {
        self.close_span();
        let Some(open) = self.xs.open.take() else { return Vec::new() };
        let c = self.cur;
        self.store_halves(open.base, open.used, extra);
        let meets = !open.synced || !extra.is_empty();
        if meets {
            self.group_sync(c);
        }
        let lds = self.s.lds();
        let one = self.s.m.i32(1);
        let mut got = Vec::new();
        for k in 0..open.used + extra.len() as u32 {
            let kk = self.s.m.i32(2 * k);
            let first = self.s.m.bin(c, Bin::Add, open.base, kk);
            let k1 = self.s.m.bin(c, Bin::Add, first, one);
            let p0 = self.s.m.element(c, lds, first);
            let p1 = self.s.m.element(c, lds, k1);
            got.push((self.s.m.load(c, p0), self.s.m.load(c, p1)));
        }
        for wait in open.waits {
            match wait {
                Wait::First { w, k, only_lo } => {
                    let r = if only_lo {
                        got[k as usize].0
                    } else {
                        let ((lo_has, hi_has), (lo, hi)) = (got[k as usize], got[k as usize + 1]);
                        self.first_of_halves((lo_has, hi_has), (lo, hi))
                    };
                    self.vals.insert(w, Val::I32(r));
                }
                Wait::Reduction { key: (op, ..), r, k, outs } => {
                    let (lo, hi) = got[k as usize];
                    let joined = self.reduction_joins(op, r, None, lo, hi);
                    let v = if matches!(op, Op::AddF | Op::MinF | Op::MaxF) { self.as_int(joined) } else { joined };
                    for w in outs {
                        self.vals.insert(w, Val::I32(v));
                    }
                }
                Wait::F64 { k, outs, .. } => {
                    let (lo, hi) = self.f64_joins(got[k as usize], got[k as usize + 1]);
                    for (w, high) in outs {
                        self.vals.insert(w, Val::I32(if high { hi } else { lo }));
                    }
                }
            }
        }
        self.xs.waiting.clear();
        if meets || self.xclosing {
            // (the meeting just made frees every other bank)
            self.exchange_done(c, (!self.xclosing).then_some(open.bank));
        } else {
            self.xpending |= 1 << open.bank;
        }
        got.split_off(open.used as usize)
    }

    /// An exchange of `mine` at `at` where one is gathered: made with it if it has room (what
    /// it gives back); else the gathered one is made first, and `None`, as without one.
    pub(super) fn gathered(&mut self, at: usize, mine: &[V]) -> Option<Vec<(V, V)>> {
        if !self.xbanks || at != self.cur {
            return None;
        }
        let room = self.xs.open.as_ref()?.used as usize + mine.len() <= self.xs.width as usize;
        if room {
            return Some(self.flush_with(mine));
        }
        self.flush();
        None
    }

    /// [`Self::flush_with`] with nothing more.
    pub(super) fn flush(&mut self) {
        if self.xs.open.is_some() {
            self.flush_with(&[]);
        }
    }

    /// The console wave's first lane in EXEC from the halves' (has a lane, value): the lower
    /// half's if it has one, else the upper half's (neither: lane 0, the lower half's value).
    pub(super) fn first_of_halves(&mut self, (lo_has, hi_has): (V, V), (lo, hi): (V, V)) -> V {
        let c = self.cur;
        let z = self.s.m.i32(0);
        let in_lo = self.s.m.cmp(c, pred::NE, lo_has, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi_has, z);
        let hi = self.s.m.select(c, in_hi, hi, lo);
        self.s.m.select(c, in_lo, lo, hi)
    }

    /// `v_readfirstlane_b32 inst` of `a` (under `guard`) where the two host waves exchange, in
    /// IR block `b` where values can be given by a gathered exchange ([`Self::ahead`]): this
    /// host wave's first lane in EXEC (and whether it has one) is stored to the open exchange,
    /// and the result is made when it is needed. Whether so (else it is exchanged at once).
    pub(super) fn defer_first_read(&mut self, inst: &Inst, a: V, guard: Option<V>) -> bool {
        let Fields::Valu(v) = &inst.fields else { return false };
        let Some(Operand::Scalar { code, .. }) = v.dst else { return false };
        let Some(w) = inst.write(Reg::S(code)) else { return false };
        // (a pixel program's helper lanes read their own: not here)
        if !self.ahead(self.cur_ir) || self.s.pixel || v.clamp || v.omod != 0 || v.sdwa.is_some() {
            return false;
        }
        // Every lane is in EXEC: the console's first lane is lane 0, which the lower half of
        // every console wave has; the lower half's value is the answer.
        let only_lo = guard.is_none() && super::super::shader_opt() & super::super::bitcode::opt::FIRST != 0;
        let (mine, any) = self.first_lane(a, guard);
        let gives = if only_lo {
            vec![mine]
        } else {
            let c = self.cur;
            let i32t = self.s.t.i32;
            vec![self.s.m.cast(c, Cast::ZExt, any, i32t), mine]
        };
        let k = self.defer(&gives);
        self.xs.open.as_mut().expect("opened").waits.push(Wait::First { w, k, only_lo });
        self.xs.waiting.insert(w);
        true
    }

    /// Whether IR value `v` is proven uniform across all 64 lanes of the console wave at
    /// `self.cur_ir`, allowing split-wave LDS exchange elision.
    pub(super) fn exchange_ir_uniform(&self, v: Value) -> bool {
        self.xs.uniform.contains(&v)
            || self.uniform.contains(&v)
            || self.alike.as_ref().is_some_and(|al| al.holds(v, self.cur_ir))
    }

    /// Whether a boolean expression `m` is proven identical across all 64 console lanes.
    pub(super) fn exchange_bool_uniform(&self, m: Bool) -> bool {
        self.x.st.bools.support(m).into_iter().all(|atom| match atom {
            Atom::Uniform(u) => self.exchange_ir_uniform(u),
            _ => false,
        })
    }

    /// Class-M idempotent reduction elision: if `op` is idempotent (`Min`/`Max`/`Or`/`And`),
    /// `src` is proven console-wave-uniform, and `mask` is proven console-wave-uniform, both
    /// Wave32 halves compute the exact same result without an LDS meeting.
    pub(super) fn can_elide_reduction(&self, op: Op, src: Value, mask: Value) -> bool {
        matches!(op, Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF | Op::Or | Op::And)
            && self.exchange_ir_uniform(src)
            && self.x.st.masks.get(&mask).is_some_and(|&m| self.exchange_bool_uniform(m))
    }

    /// Section value `w` of IR block `b` ([`Self::section_inst`]) whose shape is a reduction
    /// over every lane (`Shape::Active`, a 64-bit float sum) the two host waves exchange, where
    /// values can be given by a gathered exchange: this host wave's part is stored to the open
    /// exchange, and `w` is made when it is needed. Whether so.
    pub(super) fn defer_section(&mut self, b: usize, w: Value, shape: Shape) -> Result<bool, Why> {
        if self.xs.taken.contains(&w) {
            // (taken ahead with an earlier section's, [`Self::batch_sections`])
            return Ok(true);
        }
        if !self.ahead(b) {
            return Ok(false);
        }
        match shape {
            Shape::Active(op, src, mask, ident) if op != Op::AddH => {
                if self.can_elide_reduction(op, src, mask) {
                    return Ok(false);
                }
                let key = (op, src, mask, ident);
                let same = self.xs.open.as_mut().and_then(|o| {
                    o.waits.iter_mut().find_map(|wt| match wt {
                        Wait::Reduction { key: kk, outs, .. } if *kk == key => Some(outs),
                        _ => None,
                    })
                });
                if let Some(outs) = same {
                    outs.push(w);
                } else {
                    let x = self.reduction_input(src, mask, ident)?;
                    self.s.flags |= flags::WAVE_OPS;
                    let r = self.host_reduction(op, x, None)?;
                    let give = self.reduction_gives(op, x, r, None);
                    let k = self.defer(&[give]);
                    self.xs.open.as_mut().expect("opened").waits.push(Wait::Reduction { key, r, k, outs: vec![w] });
                }
            }
            Shape::ActiveF64(lo, hi, mask, high) => {
                let key = (lo, hi, mask);
                let same = self.xs.open.as_mut().and_then(|o| {
                    o.waits.iter_mut().find_map(|wt| match wt {
                        Wait::F64 { key: kk, outs, .. } if *kk == key => Some(outs),
                        _ => None,
                    })
                });
                if let Some(outs) = same {
                    outs.push((w, high));
                } else {
                    let (r_lo, r_hi) = self.f64_part(lo, hi, mask)?;
                    let k = self.defer(&[r_lo, r_hi]);
                    self.xs.open.as_mut().expect("opened").waits.push(Wait::F64 { key, k, outs: vec![(w, high)] });
                }
            }
            _ => return Ok(false),
        }
        self.xs.waiting.insert(w);
        Ok(true)
    }

    /// At the whole-wave section starting at instruction `i` of IR block `b`: the reductions
    /// over every lane the sections after it in the block leave whose inputs are lowered
    /// already and whose lanes are those of a reduction of this section (the same mask) are
    /// taken now too ([`Self::defer_section`]), so that one exchange gives them with this
    /// section's even where this section's values are needed before the next section stands.
    pub(super) fn batch_sections(&mut self, b: usize, i: usize) -> Result<(), Why> {
        if !self.ahead(b) {
            return Ok(());
        }
        let p = self.x.p;
        let Some(found) = self.sections.get(&b) else { return Ok(()) };
        let masks: HashSet<Bool> = found[&i]
            .shapes
            .values()
            .filter_map(|sh| match *sh {
                Shape::Active(_, _, mask, _) | Shape::ActiveF64(_, _, mask, _) => self.x.st.masks.get(&mask).copied(),
                _ => None,
            })
            .collect();
        let mut starts: Vec<usize> = found.keys().copied().filter(|&s| s > i).collect();
        starts.sort_unstable();
        let mut ahead = Vec::new();
        for start in starts {
            let sec = &self.sections[&b][&start];
            for j in start + 1..sec.end {
                for &(_, w) in &p.blocks[b].insts[j].writes {
                    if !self.section_out.contains(&w) || self.xs.taken.contains(&w) {
                        continue;
                    }
                    let (mask, ok) = match sec.shapes.get(&w) {
                        Some(&Shape::Active(op, src, mask, _)) => (mask, op != Op::AddH && self.stands(src)),
                        Some(&Shape::ActiveF64(lo, hi, mask, _)) => (mask, self.stands(lo) && self.stands(hi)),
                        _ => continue,
                    };
                    if ok && self.x.st.masks.get(&mask).is_some_and(|m| masks.contains(m)) {
                        ahead.push((w, sec.shapes[&w]));
                    }
                }
            }
        }
        for (w, shape) in ahead {
            if self.defer_section(b, w, shape)? {
                self.xs.taken.insert(w);
            }
        }
        Ok(())
    }
}
