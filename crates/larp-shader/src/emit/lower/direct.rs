//! Table constant views promoted to dedicated root SRVs (`SLOT_DIRECT_BASE + k`,
//! `DirectConstant`). Ported from upstream `larpcity/larp` PR #3458 (GPL-3.0-or-later).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{Lowered, Parts};
use crate::gfx10::{Fields, NULL, Operand};
use crate::native::{HwStage, ResourceType, RootType};
use crate::resource::{Address, Role, Site, Source};

#[cfg(test)]
thread_local! {
    /// Tests: a view `lower` tries first as if [`direct_candidates`] had found it.
    pub(crate) static FORCED_DIRECT: std::cell::Cell<Option<((u8, u32), u32, u32)>> =
        const { std::cell::Cell::new(None) };
}

/// The table constant views an attempt of `lower` reads through root SRVs of their own
/// (`emit::DirectConstant`), by place (root parameter, entry); and the first one it found
/// read otherwise (`Lower::clash`), which the next attempt reads through the lists.
pub(super) struct Direct {
    pub(super) places: HashMap<(u8, u32), super::super::DirectConstant>,
    pub(super) clash: std::cell::Cell<Option<(u8, u32)>>,
}

impl Direct {
    /// `candidates` ([`direct_candidates`]) at `t<SLOT_DIRECT_BASE + k>` in their order.
    pub(super) fn of(candidates: &[((u8, u32), u32, u32)]) -> Direct {
        let places = candidates
            .iter()
            .enumerate()
            .map(|(k, &((table_param, entry), end, _))| {
                let root_slot = super::super::shader::SLOT_DIRECT_BASE + k as u8;
                (
                    (table_param, entry),
                    super::super::DirectConstant {
                        root_slot,
                        table_param,
                        entry,
                        end,
                    },
                )
            })
            .collect();
        Direct {
            places,
            clash: std::cell::Cell::new(None),
        }
    }
}

/// The places (root parameter, entry) of the tables' constant views the program reads only by
/// scalar buffer loads at offsets fixed in its code below 64 KiB, each from a descriptor loaded
/// from that fixed place alone (no choice, no lane's own, not read as numbers or as any other
/// kind of view, nothing of the table read at a place the code computes): with the end of the
/// bytes read and the count of loads, most loads first (then by place, so a translation is
/// the same every time). `lower` reads the first of them through root SRVs of their own.
pub(super) fn direct_candidates(x: &Parts, scalar: &HashMap<Site, Address>) -> Vec<((u8, u32), u32, u32)> {
    let table = |load: &Site| {
        let a = *scalar.get(load)?;
        let rp = x.native.layout.get(a.param).filter(|p| p.root == RootType::Table)?;
        Some((a, rp))
    };
    // The end of what the scalar buffer load at `site` reads, at a fixed offset.
    let fixed_end = |site: Site| {
        let inst = &x.p.blocks[site.0].insts[site.1];
        let count = match inst.name().strip_prefix("s_buffer_load_dword")? {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return None,
        };
        let Fields::Smem {
            offset,
            soffset: Operand::Scalar { code: NULL, .. },
            ..
        } = inst.fields
        else {
            return None;
        };
        let end = u32::try_from(offset).ok()?.checked_add(4 * count)?;
        (end <= 1 << 16).then_some(end)
    };
    // Tables read at a place the code computes, and the places' reads (None: one not so).
    let mut whole = HashSet::new();
    let mut places: BTreeMap<(u8, u32), Option<(u32, u32)>> = BTreeMap::new();
    for d in &x.res.descriptors {
        for leaf in d.source.leaves() {
            if let Source::Built { address, .. } = leaf
                && let Some(rp) = x
                    .native
                    .layout
                    .get(address.param)
                    .filter(|p| p.root == RootType::Table)
            {
                whole.insert(rp.slot);
            }
            let (Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf else {
                continue;
            };
            let Some((a, rp)) = table(load) else {
                continue;
            };
            if a.dynamic.is_some() || x.res.waterfall.loads.contains(load) {
                whole.insert(rp.slot);
                continue;
            }
            let dword = a.offset / 4 + u32::from(*first);
            // A view the program reads as raw bytes (`Lower::smem`) by its used-resource entry.
            let srv = x
                .native
                .used
                .iter()
                .filter(|u| {
                    u.root == RootType::Table
                        && u.user_data == rp.user_data
                        && u.table_offset_dwords <= dword
                })
                .max_by_key(|u| u.table_offset_dwords)
                .is_some_and(|u| u.kind == ResourceType::Srv);
            let read = (d.role == Role::Resource
                && matches!(d.source, Source::Loaded { .. })
                && !srv)
                .then(|| fixed_end(d.site))
                .flatten();
            let e = places.entry((rp.slot, dword / 8)).or_insert(Some((0, 0)));
            *e = e.zip(read).map(|((end, n), r)| (end.max(r), n + 1));
        }
    }
    let mut found: Vec<_> = places
        .into_iter()
        .filter(|(place, _)| !whole.contains(&place.0))
        .filter_map(|(place, e)| e.map(|(end, n)| (place, end, n)))
        .collect();
    found.sort_by_key(|&(place, _, n)| (std::cmp::Reverse(n), place));
    found
}

/// The root signature dwords the host spends on `l`'s bindings (`larp-gpu`'s `HostPipeline`):
/// its user data, two a root view, one the lists' table; two a root UAV (some are one-view
/// tables, one).
pub(super) fn root_dwords(l: &Lowered) -> u32 {
    let user = l
        .user_data
        .iter()
        .map(|u| u.index + 1)
        .max()
        .unwrap_or(0)
        .next_multiple_of(4);
    let srvs: u32 = l
        .root_srvs
        .iter()
        .map(|&s| if s == super::super::shader::SLOT_TABLES { 1 } else { 2 })
        .sum();
    user + srvs + 2 * (l.root_cbvs.len() + l.root_uavs.len()) as u32
}

/// The most root signature dwords ([`root_dwords`]) a program may reach with views read
/// through root SRVs of their own: D3D12 allows 64 to a root signature, which a graphics
/// pipeline's stages share (a vertex or mesh stage and a pixel stage, 30 each, with room for
/// the quad mask stage's); a compute one has it alone.
pub(super) fn direct_budget(stage: HwStage) -> u32 {
    if stage == HwStage::Cs { 56 } else { 30 }
}
