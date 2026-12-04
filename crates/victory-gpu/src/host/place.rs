//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU (the
/// destinations of the copies at their place that flights writing `written`
/// keep out of title memory). With `fills` ([`fill_card`], where the
/// submission is prepared behind those flights): not a fill that the card
/// reads out of the copy's host copy instead ([`kept_fills`]). With
/// [`order_aware`]: not a step that stands ahead of every such copy whose
/// destination it reads. `count`: whether this is the one look of a
/// submission that the frame-rate line counts ([`ORDER`]).
///
/// Ported from `vi-rdna4/VIctory-9070XT` (`7b47335`, GPL-3.0).
pub(super) fn read_by(runs: &[&HostList], written: &[(usize, usize)], ranges: Vec<(usize, usize)>, fills: bool, count: bool) -> bool {
    let (read, spared) = read_by_left(runs, written, ranges, fills, |_, _| false);
    if count && order_aware() {
        if read {
            ORDER[1].fetch_add(1, Ordering::Relaxed);
        } else if spared {
            ORDER[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    read
}

/// [`read_by`], but for the copies and fills that `taken` names (their list
/// by address, their place in it): those are done on the card in front of the
/// lists ([`card_steps`]) and read nothing on the CPU. With the answer, and
/// only with [`order_aware`]: whether a step that the rule without it waits
/// for was let go on for its place ([`read_in_order`]).
fn read_by_left(
    runs: &[&HostList],
    written: &[(usize, usize)],
    mut ranges: Vec<(usize, usize)>,
    fills: bool,
    taken: impl Fn(usize, usize) -> bool,
) -> (bool, bool) {
    join_ranges(&mut ranges, []);
    let carded = if fills { carded_steps(&kept_fills(runs, written)) } else { Vec::new() };
    let order = order_aware();
    // With `order`: the steps that read one of `ranges` or keep a
    // destination out of title memory, in the submission's order.
    let mut steps: Vec<InOrder> = Vec::new();
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().steps().iter().enumerate() {
            // What it reads on the CPU.
            let read: Option<(usize, usize)> = match step {
                Step::Fill(..) if !carded.is_empty() && carded.contains(&(at, i)) => None,
                Step::Copy(..) | Step::Fill(..) if taken(at, i) => None,
                &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => Some((src, src + len)),
                Step::Texture(staging) | Step::GpuTexture(staging, _) => {
                    let (at, len) = staging.memory();
                    Some((at, at + len))
                }
                &Step::Plane((at, len), _) => Some((at, at.saturating_add(len))),
                Step::Host(_, (from, to)) => Some((*from, *to)),
                Step::Placed(p) if p.from.is_some() => Some((p.src, p.src + p.len)),
                _ => None,
            };
            let read = read.filter(|r| touches(&ranges, r.0, r.1));
            if !order {
                if read.is_some() {
                    return (true, false);
                }
                continue;
            }
            let kept = match step {
                Step::Placed(p) if !matches!(p.waits(written), Waits::No) => Some((p.dst, p.dst + p.len)),
                _ => None,
            };
            if read.is_some() || kept.is_some() {
                steps.push((read, kept));
            }
        }
    }
    if !order {
        return (false, false);
    }
    read_in_order(&steps, written)
}

/// Whether a step that reads the destination of a copy at its place on the
/// CPU waits for flights only where it stands behind that copy
/// (`VICTORY_PLACED_ORDER_AWARE`, on by default; `0` to disable).
pub(super) fn order_aware() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_ORDER_AWARE").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`order_aware`], of the one counted
/// look a submission ([`read_by`]): waits not taken, every step that reads a
/// copy kept out of title memory standing ahead of it; and waits taken still.
static ORDER: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A step, as [`read_in_order`] sees it: the title memory it reads on the
/// CPU (from, to) if that meets the destination of a copy at its place kept
/// out of title memory, anywhere in the submission; and the destination it
/// keeps out itself, if it is such a copy.
type InOrder = (Option<(usize, usize)>, Option<(usize, usize)>);

/// With [`order_aware`], for the `steps` of a submission in their order and
/// flights that may write `written` (in order, joined): whether one of them
/// waits (it reads a destination kept out by a copy ahead of it, or bytes
/// that flights may write), and whether one ahead of that was let go on.
fn read_in_order(steps: &[InOrder], written: &[(usize, usize)]) -> (bool, bool) {
    // The destinations kept out so far.
    let mut ahead: Vec<(usize, usize)> = Vec::new();
    let mut spared = false;
    for &(read, kept) in steps {
        if let Some((from, to)) = read {
            if ahead.iter().any(|r| from < r.1 && r.0 < to) || touches(written, from, to) {
                return (true, spared);
            }
            spared = true;
        }
        // (Behind its own read: a copy does not read what it writes.)
        ahead.extend(kept);
    }
    (false, spared)
}

/// Whether a fill of upload memory that reads the destination of a copy at
/// its place, behind that copy, is left to the card where flights keep the
/// copy out of title memory (`VICTORY_PLACED_FILL_CARD`, on by default; `0`
/// to disable).
pub(super) fn fill_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILL_CARD").is_none_or(|v| v != "0"))
}

/// With [`fill_card`]: whether a fill whose bytes several copies at their
/// place write between them is left to the card too
/// (`VICTORY_PLACED_FILL_MULTI`, on by default; `0` to disable).
pub(super) fn fill_multi() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| fill_card() && std::env::var_os("VICTORY_PLACED_FILL_MULTI").is_none_or(|v| v != "0"))
}

/// Whether steps are not given to the card in front of a submission
/// ([`card_steps`]) where that would leave a copy at its place read on the CPU
/// with bytes that are not there yet (`VICTORY_PLACED_STALE_FIX`, on by
/// default; `0` to disable).
pub(super) fn stale_fix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_STALE_FIX").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`stale_fix`]: submissions refused to
/// [`card_steps`] for a copy at its place that takes its source on the CPU,
/// and for a step left on the CPU that reads a copy kept out of title memory.
static STALE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`stale_fix`], before [`card_steps`] gives steps of `runs` to the
/// card, flights in the air writing `written`: whether a copy at its place
/// would be read on the CPU with bytes that are not there yet (see
/// [`stale_fix`]). `taken`: the copies and fills the card would do (their
/// list by address, their place in it).
pub(super) fn left_stale(runs: &[&HostList], written: &[(usize, usize)], taken: impl Fn(usize, usize) -> bool) -> bool {
    let mut placed: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        for step in list.deferred().steps().iter() {
            let Step::Placed(p) = step else {
                continue;
            };
            match p.waits(written) {
                Waits::No => {}
                Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                Waits::Yes => {
                    STALE[0].fetch_add(1, Ordering::Relaxed);
                    return true;
                }
            }
        }
    }
    let stale = !placed.is_empty() && read_by_left(runs, written, placed, fill_card(), taken).0;
    if stale {
        STALE[1].fetch_add(1, Ordering::Relaxed);
    }
    stale
}

/// Since the last frame-rate line, with [`fill_card`]: fills left to the
/// card; fills that waited for flights, by why ([`Stays::place`], 1 to 7);
/// and, of the fills left to the card, those of several copies
/// ([`fill_multi`]).
static FILLS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// A step of a submission, as [`fill_from`] sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    /// A copy at its place: its destination, the host copy of it (by
    /// address), and whether flights keep it out of title memory.
    Placed { dst: usize, len: usize, shadow: usize, kept: bool },
    /// A title buffer copy done in title memory: its destination.
    Copy { dst: usize, len: usize },
    /// A fill of upload memory: what it reads, and whether a descriptor slot
    /// of its own shows its memory.
    Fill { src: usize, len: usize, slot: bool },
    /// Shaders are declared to write a host copy (by address).
    Shader { at: usize, len: usize, shadow: usize },
    /// A step of ours that may write title memory anywhere.
    Run,
    /// Anything that writes no title memory and no host copy.
    Other,
}

/// Why a fill that reads a copy kept out of title memory waits for flights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stays {
    /// Its memory is not shown by a descriptor slot of its own.
    NoSlot,
    /// A constant view cannot show its bytes where they lie in the host copy.
    Place,
    /// A copy at its place behind it writes bytes it reads (the draws that
    /// read its slot may stand behind that copy or ahead of it).
    Behind,
    /// Several copies at their place ahead of it write its bytes between
    /// them, and nothing else is in the way: [`fill_multi`] reads them on
    /// the card.
    Several,
    /// It reads bytes that no copy at its place ahead of it writes: title
    /// memory's own, which the host copy is not brought up to date with here.
    Partly,
    /// The copies that write its bytes write two host copies: no one view
    /// shows them all.
    Copies,
    /// Something else of the submission writes its bytes, or may: a copy
    /// done in title memory, a step of ours that runs, shaders (a declared
    /// write that is not a copy's own); or its list is named twice in the
    /// submission and the other time it cannot be read on the card.
    Other,
}

impl Stays {
    /// Its place in [`FILLS`].
    fn place(self) -> usize {
        match self {
            Stays::NoSlot => 1,
            Stays::Place => 2,
            Stays::Behind => 3,
            Stays::Several => 4,
            Stays::Partly => 5,
            Stays::Copies => 6,
            Stays::Other => 7,
        }
    }
}

/// For the fill at `i` of a submission's steps `seen`: the copies at their
/// place whose host copy holds, behind the last of them, every byte the fill
/// would read in title memory once nothing in the air kept a copy out of it:
/// the place of the last, and how many they are (more than one only with
/// `multi`, [`fill_multi`]). `None`: the fill reads no copy that is kept out,
/// and is done as ever.
fn fill_from(seen: &[Seen], i: usize, multi: bool) -> Result<Option<(usize, usize)>, Stays> {
    let Some(&Seen::Fill { src, len, slot }) = seen.get(i) else {
        return Ok(None);
    };
    let read = (src, src + len);
    let meets = |at: usize, n: usize| n != 0 && len != 0 && at < read.1 && read.0 < at + n;
    if !seen.iter().any(|s| matches!(*s, Seen::Placed { dst, len, kept: true, .. } if meets(dst, len))) {
        return Ok(None);
    }
    let mut copies: Vec<(usize, (usize, usize, usize))> = Vec::new();
    for (k, s) in seen.iter().enumerate() {
        match *s {
            Seen::Run => return Err(Stays::Other),
            Seen::Copy { dst, len } if meets(dst, len) => return Err(Stays::Other),
            Seen::Placed { dst, len, shadow, .. } if meets(dst, len) => copies.push((k, (shadow, dst, len))),
            _ => {}
        }
    }
    if seen.iter().any(|s| matches!(*s, Seen::Shader { at, len, shadow } if meets(at, len) && !copies.iter().any(|c| c.1 == (shadow, at, len)))) {
        return Err(Stays::Other);
    }
    let Some(&(last, (into, _, _))) = copies.last() else {
        return Err(Stays::Other);
    };
    if copies.iter().any(|&(k, _)| k > i) {
        return Err(Stays::Behind);
    }
    if copies.iter().any(|&(_, (shadow, _, _))| shadow != into) {
        return Err(Stays::Copies);
    }
    let mut covered: Vec<(usize, usize)> = Vec::new();
    join_ranges(&mut covered, copies.iter().map(|&(_, (_, dst, n))| (dst, dst + n)));
    if !covered.iter().any(|r| r.0 <= read.0 && read.1 <= r.1) {
        return Err(Stays::Partly);
    }
    if !slot {
        return Err(Stays::NoSlot);
    }
    if copies.len() > 1 && !multi {
        return Err(Stays::Several);
    }
    Ok(Some((last, copies.len())))
}

/// Whether a constant view can show `len` bytes at the card address `gpu`
/// of a buffer that has `room` bytes from there on: views begin at a
/// multiple of 256 bytes and are of one (64 KiB at most).
fn fits(gpu: u64, len: usize, room: u64) -> bool {
    const LARGEST: usize = 64 << 10;
    len != 0 && len <= LARGEST && gpu.is_multiple_of(256) && (len as u64).next_multiple_of(256) <= room
}

/// What the card reads for a fill: the host copy, the title address, the
/// bytes, the fill's slot (title heap, slot), and how many copies at their
/// place wrote the bytes.
type FromCopy = (std::sync::Arc<Shadow>, usize, usize, (usize, u32), usize);

/// A fill that reads the destination of a copy at its place which flights
/// keep out of title memory: its list (by address) and its place in it, and
/// what the card reads instead, or why it waits.
struct KeptFill {
    list: usize,
    step: usize,
    how: Result<FromCopy, Stays>,
    /// Whether it waits by its place too ([`order_aware`]'s rule): a copy
    /// kept out ahead of it writes bytes it reads, or flights may.
    behind: bool,
}

/// Those of `runs`, with flights in the air that may write `written`.
fn kept_fills(runs: &[&HostList], written: &[(usize, usize)]) -> Vec<KeptFill> {
    let mut seen = Vec::new();
    let mut steps = Vec::new();
    let mut kept: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        let at = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().steps().iter().enumerate() {
            seen.push(match step {
                Step::Placed(p) => {
                    let keeps = !matches!(p.waits(written), Waits::No);
                    if keeps {
                        kept.push((p.dst, p.dst + p.len));
                    }
                    Seen::Placed {
                        dst: p.dst,
                        len: p.len,
                        shadow: std::sync::Arc::as_ptr(&p.shadow) as usize,
                        kept: keeps,
                    }
                }
                &Step::Copy(dst, _, len) => Seen::Copy { dst, len },
                Step::Fill(_, src, len, to) => Seen::Fill {
                    src: *src,
                    len: *len,
                    slot: matches!(to, Some(card_steps::FillTo::Slot(..))),
                },
                Step::GpuWrite(shadow, at, len) => Seen::Shader {
                    at: *at,
                    len: *len,
                    shadow: std::sync::Arc::as_ptr(shadow) as usize,
                },
                Step::Run(_) => Seen::Run,
                _ => Seen::Other,
            });
            steps.push((at, i));
        }
    }
    if kept.is_empty() {
        return Vec::new();
    }
    join_ranges(&mut kept, []);
    let multi = fill_multi();
    let step_of = |(at, i): (usize, usize)| runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == at).map(|l| (l, i));
    let mut out = Vec::new();
    for (i, s) in seen.iter().enumerate() {
        let &Seen::Fill { src, len, .. } = s else {
            continue;
        };
        if !touches(&kept, src, src + len) {
            continue;
        }
        let how = match fill_from(&seen, i, multi) {
            Ok(None) => continue,
            Err(why) => Err(why),
            Ok(Some((place, copies))) => {
                let shadow = step_of(steps[place]).and_then(|(list, k)| match list.deferred().steps().get(k) {
                    Some(Step::Placed(p)) => Some(p.shadow.clone()),
                    _ => None,
                });
                let slot = step_of(steps[i]).and_then(|(list, k)| match list.deferred().steps().get(k) {
                    Some(Step::Fill(_, _, _, Some(card_steps::FillTo::Slot(heap, index)))) => Some((*heap, *index)),
                    _ => None,
                });
                match (shadow, slot) {
                    (Some(shadow), Some(slot)) => {
                        let inside = !shadow.in_place()
                            && shadow.offset_in(src as u64).is_some()
                            && shadow.offset_in((src + len - 1) as u64).is_some();
                        let offset = if inside { shadow.offset(src as u64) } else { 0 };
                        // SAFETY: a live buffer.
                        let gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() } + offset;
                        match inside && fits(gpu, len, shadow.width().saturating_sub(offset)) {
                            true => Ok((shadow, src, len, slot, copies)),
                            false => Err(Stays::Place),
                        }
                    }
                    _ => Err(Stays::Other),
                }
            }
        };
        let meets = |at: usize, n: usize| n != 0 && len != 0 && at < src + len && src < at + n;
        let behind = touches(written, src, src + len)
            || seen[..i].iter().any(|s| matches!(*s, Seen::Placed { dst, len, kept: true, .. } if meets(dst, len)));
        out.push(KeptFill {
            list: steps[i].0,
            step: steps[i].1,
            how,
            behind,
        });
    }
    out
}

/// The steps of `fills` that the card reads (their list by address, their
/// place in it). A list that a submission names twice has each step twice:
/// only if both can be.
fn carded_steps(fills: &[KeptFill]) -> Vec<(usize, usize)> {
    let waits = |f: &KeptFill| fills.iter().any(|g| (g.list, g.step) == (f.list, f.step) && g.how.is_err());
    fills.iter().filter(|f| !waits(f)).map(|f| (f.list, f.step)).collect()
}

/// With [`fill_card`], where `runs` are about to wait for the flights that
/// write `written` because a step reads a copy at its place: the fills among
/// those steps are counted for the frame-rate line, by why they wait.
pub(super) fn fills_stayed(runs: &[&HostList], written: &[(usize, usize)]) {
    if !fill_card() {
        return;
    }
    let fills = kept_fills(runs, written);
    let carded = carded_steps(&fills);
    let order = order_aware();
    for f in &fills {
        if order && !f.behind {
            continue;
        }
        let why = match &f.how {
            Err(why) => why.place(),
            Ok(_) if !carded.contains(&(f.list, f.step)) => Stays::Other.place(),
            Ok(_) => continue,
        };
        FILLS[why].fetch_add(1, Ordering::Relaxed);
    }
}

/// The fills of a submission that the card reads out of a host copy
/// ([`fill_card`]): the CPU leaves them out.
#[derive(Default)]
pub(super) struct Carded(Vec<(usize, usize)>);

impl Carded {
    /// Whether step `i` of `list` is one.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        !self.0.is_empty() && self.0.contains(&(std::ptr::from_ref(list) as usize, i))
    }
}

/// Under the submission lock, before the steps of `runs` are done, with
/// `air` what flights may write now (what the steps go by): the fills that
/// read a copy at its place which `air` keeps out of title memory, and can
/// be read on the card ([`fill_card`]), have their slots pointed at the
/// copy's host copy. Not those `taken` otherwise ([`card_steps`]).
pub(super) fn fills_on_card(runs: &[&HostList], air: &[(usize, usize)], taken: impl Fn(&HostList, usize) -> bool) -> Carded {
    if !fill_card() || air.is_empty() {
        return Carded::default();
    }
    // (Most submissions have no copy at its place.)
    let placed = |l: &&HostList| {
        l.deferred()
            .steps()
            .iter()
            .any(|s| matches!(s, Step::Placed(p) if !matches!(p.waits(air), Waits::No)))
    };
    if !runs.iter().any(placed) {
        return Carded::default();
    }
    let fills = kept_fills(runs, air);
    let steps = carded_steps(&fills);
    let mut out = Vec::new();
    for f in &fills {
        let Ok((shadow, src, len, (heap, index), copies)) = &f.how else {
            continue;
        };
        let Some(list) = runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == f.list) else {
            continue;
        };
        if !steps.contains(&(f.list, f.step)) || out.contains(&(f.list, f.step)) || taken(list, f.step) {
            continue;
        }
        // SAFETY: a live buffer.
        let gpu = unsafe { shadow.buffer.GetGPUVirtualAddress() } + shadow.offset(*src as u64);
        // (A heap that is gone: nothing can read the slot. The list holds
        // the host copy via `Step::Placed`; the slot holds its buffer.)
        crate::descriptor::constant_slot(*heap, *index, &shadow.buffer, gpu, *len as u32);
        FILLS[0].fetch_add(1, Ordering::Relaxed);
        if *copies > 1 {
            FILLS[8].fetch_add(1, Ordering::Relaxed);
        }
        out.push((f.list, f.step));
    }
    Carded(out)
}

/// For the frame-rate line.
pub(super) fn log_fills(frames: f64) {
    let n: Vec<f64> = FILLS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let stale: Vec<f64> = STALE.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if stale_fix() && stale.iter().any(|v| *v != 0.0) {
        tracing::info!(
            "submissions refused to card_steps per frame (VICTORY_PLACED_STALE_FIX): {:.2} ({:.2} CPU-source placed copy, {:.2} CPU step reading kept placed copy)",
            stale[0] + stale[1],
            stale[0],
            stale[1],
        );
    }
    let order: Vec<f64> = ORDER.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if order_aware() && order.iter().any(|v| *v != 0.0) {
        tracing::info!(
            "placed-copy waits per frame (VICTORY_PLACED_ORDER_AWARE): {:.2} spared (reader ahead of copy), {:.2} waited",
            order[0],
            order[1],
        );
    }
    if n.iter().all(|v| *v == 0.0) {
        return;
    }
    tracing::info!(
        "placed fills on card per frame (VICTORY_PLACED_FILL_CARD={}, multi={}): {:.2} on card ({:.2} multi-copy); {:.2} waited \
         (no_slot={:.2}, place={:.2}, behind={:.2}, several={:.2}, partly={:.2}, copies={:.2}, other={:.2})",
        if fill_card() { "on" } else { "off" },
        if fill_multi() { "on" } else { "off" },
        n[0],
        n[8],
        n[1..8].iter().sum::<f64>(),
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
    );
}

/// Whether the host device supports D3D12 Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`).
pub(super) fn enhanced_barriers(host: &Host) -> bool {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

/// Builds the scoped `D3D12_GLOBAL_BARRIER` for [`copy_barrier`]: synchronizes
/// shaders, indirect argument fetch, index input, copies, and (when
/// `raytracing` is active) raytracing acceleration-structure builds with
/// `CopyBufferRegion` without draining `RENDER_TARGET` or `DEPTH_STENCIL`
/// pipelines (`ReTerryDavis/ReVIctory`, commit `1ee967b`, GPL-3.0).
fn copy_barrier_desc(before: bool, raytracing: bool) -> D3D12_GLOBAL_BARRIER {
    let mut shader_sync = D3D12_BARRIER_SYNC_ALL_SHADING
        | D3D12_BARRIER_SYNC_COPY
        | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
        | D3D12_BARRIER_SYNC_INDEX_INPUT;
    if raytracing {
        shader_sync |= D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
    }
    let buffer_access = D3D12_BARRIER_ACCESS_VERTEX_BUFFER
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER
        | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
        | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
        | D3D12_BARRIER_ACCESS_COPY_DEST
        | D3D12_BARRIER_ACCESS_COPY_SOURCE;
    if before {
        D3D12_GLOBAL_BARRIER {
            SyncBefore: shader_sync,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: buffer_access,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST | D3D12_BARRIER_ACCESS_COPY_SOURCE,
        }
    } else {
        D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: shader_sync,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: buffer_access,
        }
    }
}

/// Scoped buffer-copy barrier for `place_copy` / `place_source`: uses an
/// enhanced global barrier scoped to buffer/copy/shader stages (never draining
/// `RENDER_TARGET` or `DEPTH_STENCIL` pipelines) and falls back to
/// [`wait_for_all`] when enhanced barriers are unavailable.
///
/// Ported from `ReTerryDavis/ReVIctory` (commit `1ee967b`, GPL-3.0).
///
/// # Safety
/// An open list.
unsafe fn copy_barrier(host: &Host, rec: &super::rec::Rec, before: bool) {
    if enhanced_barriers(host)
        && let Ok(list7) = rec.cast::<ID3D12GraphicsCommandList7>()
    {
        let barrier = [copy_barrier_desc(before, crate::hwrt::active())];
        // SAFETY: caller's open list; `rec.cast()` flushed any buffered
        // barriers via `Deref`; `barrier` has valid D3D12 sync/access scopes.
        unsafe {
            list7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: barrier.as_ptr(),
                },
            }]);
        }
        return;
    }
    // SAFETY: fallback when enhanced barriers are not supported.
    unsafe { wait_for_all(host, rec) };
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
pub(super) unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    let enhanced = enhanced_barriers(host);
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written() && !s.in_place())
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { copy_barrier(host, &self.list, true) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.barriers(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        copy_barrier(host, &self.list, true);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        unsafe { copy_barrier(host, &self.list, false) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.steps().push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        deferred.title_written();
        self.changed_something();
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            copy_barrier(host, &self.list, true);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.barriers(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            copy_barrier(host, &self.list, false);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    pub(crate) fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let size = uav_pool::uav_bucket_size(len);
        let buffer = uav_pool::take_uav(host, size)?;
        name(&buffer, || "bytes between copies".into());
        self.deferred().between_uavs.push((buffer.clone(), size));
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::{InOrder, Seen, Stays, fill_from, fits, read_in_order};

    /// A step that reads `from..to`, which meets a destination kept out.
    fn reads(from: usize, to: usize) -> InOrder {
        (Some((from, to)), None)
    }

    /// A copy at its place kept out of title memory, to `from..to`.
    fn keeps(from: usize, to: usize) -> InOrder {
        (None, Some((from, to)))
    }

    /// `VICTORY_PLACED_ORDER_AWARE`: a step ahead of the copy whose
    /// destination it reads does not wait; one behind it does.
    #[test]
    fn a_step_ahead_of_the_copy_it_reads_does_not_wait() {
        let written = [(0x10_0000, 0x20_0000)];
        assert_eq!(read_in_order(&[reads(0x1000, 0x1230), keeps(0x1000, 0x1230)], &written), (false, true));
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230), reads(0x1000, 0x1230)], &written), (true, false));
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230), reads(0x122f, 0x2000)], &written), (true, false));
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230), reads(0x800, 0x1001)], &written), (true, false));
        let steps = [reads(0x1000, 0x1230), keeps(0x1000, 0x1230), reads(0x1000, 0x1230)];
        assert_eq!(read_in_order(&steps, &written), (true, true));
        let steps = [
            keeps(0x1000, 0x1100),
            reads(0x2000, 0x2100),
            keeps(0x2000, 0x2100),
            reads(0x3000, 0x3100),
            keeps(0x3000, 0x3100),
        ];
        assert_eq!(read_in_order(&steps, &written), (false, true));
        let steps = [keeps(0x1000, 0x1100), keeps(0x2000, 0x2100), reads(0x2000, 0x2100)];
        assert_eq!(read_in_order(&steps, &written), (true, false));
        assert_eq!(read_in_order(&[keeps(0x1000, 0x1230)], &written), (false, false));
        assert_eq!(read_in_order(&[], &written), (false, false));
    }

    /// A step ahead of the copy waits still where flights may write what it
    /// reads: the landing would change those bytes under it.
    #[test]
    fn a_step_ahead_of_the_copy_waits_for_what_flights_write() {
        let steps = [reads(0x1000, 0x1230), keeps(0x1000, 0x1230)];
        for written in [[(0x1000, 0x1230)], [(0x1200, 0x4000)], [(0, 0x1001)]] {
            assert_eq!(read_in_order(&steps, &written), (true, false), "{written:?}");
        }
        for written in [[(0x1230, 0x4000)], [(0, 0x1000)]] {
            assert_eq!(read_in_order(&steps, &written), (false, true), "{written:?}");
        }
        assert_eq!(read_in_order(&steps, &[]), (false, true));
    }

    /// A copy at its place that takes its source on the CPU is a reader and
    /// a copy at once: it reads ahead of what it writes, and what stands
    /// behind it reads its destination.
    #[test]
    fn a_copy_that_reads_on_the_cpu_stands_ahead_of_itself() {
        let written = [(0x10_0000, 0x20_0000)];
        let both: InOrder = (Some((0x1000, 0x1100)), Some((0x1000, 0x1100)));
        assert_eq!(read_in_order(&[both], &written), (false, true));
        assert_eq!(read_in_order(&[both, both], &written), (true, true));
        let chain: [InOrder; 2] = [(None, Some((0x1000, 0x1100))), (Some((0x1000, 0x1100)), Some((0x2000, 0x2100)))];
        assert_eq!(read_in_order(&chain, &written), (true, false));
    }

    fn placed(dst: usize, len: usize, kept: bool) -> Seen {
        Seen::Placed { dst, len, shadow: 7, kept }
    }

    fn placed_in(shadow: usize, dst: usize, len: usize) -> Seen {
        Seen::Placed { dst, len, shadow, kept: true }
    }

    fn fill(src: usize, len: usize) -> Seen {
        Seen::Fill { src, len, slot: true }
    }

    fn both(seen: &[Seen], i: usize) -> [Result<Option<(usize, usize)>, Stays>; 2] {
        [fill_from(seen, i, false), fill_from(seen, i, true)]
    }

    #[test]
    fn a_fill_behind_the_copy_it_reads_is_left_to_the_card() {
        let own = Seen::Shader { at: 0x1000, len: 0x230, shadow: 7 };
        let seen = [Seen::Other, own, placed(0x1000, 0x230, true), Seen::Other, fill(0x1000, 0x230), fill(0x9000, 64)];
        assert_eq!(both(&seen, 4), [Ok(Some((2, 1))); 2]);
        let seen = [placed(0x1000, 0x230, true), fill(0x1100, 0x130), fill(0x1000, 1), fill(0x1000, 0x230)];
        for i in [1, 2, 3] {
            assert_eq!(both(&seen, i), [Ok(Some((0, 1))); 2], "{i}");
        }
        let seen = [placed(0x1000, 0x100, true), placed(0x1100, 0x100, true), fill(0x1100, 0x100), fill(0x1000, 0x100)];
        assert_eq!(both(&seen, 2), [Ok(Some((1, 1))); 2]);
        assert_eq!(both(&seen, 3), [Ok(Some((0, 1))); 2]);
    }

    #[test]
    fn a_fill_that_reads_no_kept_copy_is_the_cpus() {
        let seen = [placed(0x1000, 0x230, false), fill(0x1000, 0x230), placed(0x2000, 0x100, true), fill(0x2100, 64), fill(0x1ff0, 16)];
        for i in [1, 3, 4, 0, 2, 9] {
            assert_eq!(both(&seen, i), [Ok(None); 2], "{i}");
        }
        assert_eq!(both(&[placed(0x1000, 0x230, true), fill(0x1000, 0)], 1), [Ok(None); 2]);
    }

    #[test]
    fn a_fill_whose_bytes_something_else_writes_waits() {
        let kept = placed(0x1000, 0x230, true);
        let stays = |seen: &[Seen], i: usize, why: Stays| assert_eq!(both(seen, i), [Err(why); 2], "{seen:?}");
        stays(&[fill(0x1000, 0x230), kept], 0, Stays::Behind);
        stays(&[kept, fill(0x1000, 0x231)], 1, Stays::Partly);
        stays(&[kept, fill(0xfff, 2)], 1, Stays::Partly);
        stays(&[kept, fill(0x1000, 0x230), placed(0x1200, 0x100, true)], 1, Stays::Behind);
        stays(&[kept, Seen::Copy { dst: 0x1220, len: 0x100 }, fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Copy { dst: 0x800, len: 0x801 }], 1, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Run], 1, Stays::Other);
        stays(&[kept, Seen::Shader { at: 0x1000, len: 0x230, shadow: 8 }, fill(0x1000, 0x230)], 2, Stays::Other);
        stays(&[kept, fill(0x1000, 0x230), Seen::Shader { at: 0x1000, len: 0x240, shadow: 7 }], 1, Stays::Other);
        let seen = [
            kept,
            Seen::Copy { dst: 0x1230, len: 0x100 },
            placed(0x800, 0x800, true),
            Seen::Shader { at: 0x1230, len: 8, shadow: 9 },
            fill(0x1000, 0x230),
        ];
        assert_eq!(both(&seen, 4), [Ok(Some((0, 1))); 2]);
    }

    #[test]
    fn a_fill_of_several_copies_ahead_is_left_to_the_card_with_multi() {
        let several = |seen: &[Seen], i: usize, last: usize, n: usize| {
            assert_eq!(both(seen, i), [Err(Stays::Several), Ok(Some((last, n)))], "{seen:?}");
        };
        let (a, b) = (placed(0x1000, 0x100, true), placed(0x1100, 0x100, true));
        several(&[a, b, fill(0x1000, 0x200)], 2, 1, 2);
        several(&[b, Seen::Other, a, fill(0x1080, 0x100)], 3, 2, 2);
        several(&[placed(0x1000, 0x180, true), Seen::Other, placed(0x1100, 0x130, true), fill(0x1040, 0x1c0)], 3, 2, 2);
        let kept = placed(0x1000, 0x230, true);
        several(&[kept, kept, fill(0x1000, 0x230)], 2, 1, 2);
        several(&[kept, kept, kept, fill(0x1010, 0x20)], 3, 2, 3);
        several(&[placed(0x1000, 0x10, false), kept, fill(0x1000, 0x230)], 2, 1, 2);
        several(&[kept, placed(0x1000, 0x10, false), fill(0x1000, 0x230)], 2, 1, 2);
        let seen = [
            Seen::Shader { at: 0x1000, len: 0x100, shadow: 7 },
            a,
            Seen::Shader { at: 0x1100, len: 0x100, shadow: 7 },
            b,
            fill(0x1000, 0x200),
        ];
        several(&seen, 4, 3, 2);
        let seen = [kept, fill(0x1000, 0x230), kept, fill(0x1000, 0x230)];
        assert_eq!(both(&seen, 1), [Err(Stays::Behind); 2]);
        several(&seen, 3, 2, 2);
    }

    #[test]
    fn a_fill_of_several_copies_waits_where_the_card_would_not_read_the_same() {
        let (a, b) = (placed(0x1000, 0x100, true), placed(0x1100, 0x100, true));
        let stays = |seen: &[Seen], i: usize, why: Stays| assert_eq!(both(seen, i), [Err(why); 2], "{seen:?}");
        stays(&[placed(0x1000, 0xd0, true), placed(0x1100, 0xd0, true), fill(0x1000, 0x1d0)], 2, Stays::Partly);
        stays(&[a, b, fill(0x1000, 0x201)], 2, Stays::Partly);
        stays(&[a, b, fill(0xfff, 0x200)], 2, Stays::Partly);
        stays(&[placed_in(7, 0x1000, 0x100), placed_in(8, 0x1100, 0x100), fill(0x1000, 0x200)], 2, Stays::Copies);
        stays(&[a, fill(0x1000, 0x200), b], 1, Stays::Behind);
        stays(&[a, b, Seen::Copy { dst: 0x11f0, len: 0x20 }, fill(0x1000, 0x200)], 3, Stays::Other);
        stays(&[a, b, fill(0x1000, 0x200), Seen::Run], 2, Stays::Other);
        stays(&[a, b, Seen::Shader { at: 0x1000, len: 0x200, shadow: 7 }, fill(0x1000, 0x200)], 3, Stays::Other);
        stays(&[a, b, Seen::Fill { src: 0x1000, len: 0x200, slot: false }], 2, Stays::NoSlot);
    }

    #[test]
    fn which_copies_are_kept_out_does_not_change_what_the_card_reads() {
        let seen = |kept: [bool; 2]| [placed(0x1000, 0x100, kept[0]), placed(0x1100, 0x100, kept[1]), fill(0x1000, 0x200)];
        for kept in [[true, true], [true, false], [false, true]] {
            assert_eq!(fill_from(&seen(kept), 2, true), Ok(Some((1, 2))), "{kept:?}");
        }
        assert_eq!(both(&seen([false, false]), 2), [Ok(None); 2]);
        assert_eq!(both(&[placed(0x1000, 0x200, true), fill(0x1000, 0x200)], 1), [Ok(Some((0, 1))); 2]);
        assert_eq!(both(&[placed(0x1000, 0x200, false), fill(0x1000, 0x200)], 1), [Ok(None); 2]);
    }

    #[test]
    fn a_fill_without_a_slot_waits() {
        let bare = Seen::Fill { src: 0x1000, len: 0x230, slot: false };
        assert_eq!(both(&[placed(0x1000, 0x230, true), bare], 1), [Err(Stays::NoSlot); 2]);
        assert_eq!(both(&[bare, placed(0x1000, 0x230, true)], 0), [Err(Stays::Behind); 2]);
        assert_eq!(both(&[placed(0x1000, 0x230, false), bare], 1), [Ok(None); 2]);
    }

    #[test]
    fn every_reason_to_wait_has_its_own_counter() {
        let all = [Stays::NoSlot, Stays::Place, Stays::Behind, Stays::Several, Stays::Partly, Stays::Copies, Stays::Other];
        let places: Vec<usize> = all.iter().map(|why| why.place()).collect();
        assert_eq!(places, (1..=7).collect::<Vec<usize>>());
        assert_eq!(super::FILLS.len(), 9);
    }

    #[test]
    fn a_constant_view_shows_the_host_copy_only_where_it_fits() {
        for len in [0xd0, 0x120, 0x230] {
            assert!(fits(0x7_0000, len, 1 << 16));
        }
        assert!(fits(0x7_0100, 0x100, 0x100));
        assert!(!fits(0x7_0100, 0x101, 0x100));
        assert!(!fits(0x7_0010, 0x40, 1 << 16));
        assert!(!fits(0x7_0000, 0, 1 << 16));
        assert!(fits(0x7_0000, 64 << 10, 1 << 16));
        assert!(!fits(0x7_0000, (64 << 10) + 1, 1 << 20));
    }

    #[test]
    fn copy_barrier_desc_excludes_render_and_depth_targets() {
        use windows::Win32::Graphics::Direct3D12::*;
        let forbidden_sync = D3D12_BARRIER_SYNC_RENDER_TARGET.0 | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0;
        let forbidden_access = D3D12_BARRIER_ACCESS_RENDER_TARGET.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0;
        let rt_sync = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0;

        for raytracing in [false, true] {
            let before = super::copy_barrier_desc(true, raytracing);
            let after = super::copy_barrier_desc(false, raytracing);
            assert_eq!(before.SyncAfter, D3D12_BARRIER_SYNC_COPY);
            assert_eq!(after.SyncBefore, D3D12_BARRIER_SYNC_COPY);
            assert_eq!(before.SyncBefore, after.SyncAfter);
            assert_eq!(before.AccessBefore, after.AccessAfter);
            assert_eq!(before.SyncBefore.0 & forbidden_sync, 0);
            assert_eq!(after.SyncAfter.0 & forbidden_sync, 0);
            assert_eq!(before.AccessBefore.0 & forbidden_access, 0);
            assert_eq!(after.AccessAfter.0 & forbidden_access, 0);
            if raytracing {
                assert_ne!(before.SyncBefore.0 & rt_sync, 0);
                assert_ne!(after.SyncAfter.0 & rt_sync, 0);
            } else {
                assert_eq!(before.SyncBefore.0 & rt_sync, 0);
                assert_eq!(after.SyncAfter.0 & rt_sync, 0);
            }
        }
    }

    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
