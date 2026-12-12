//! Batch mip transitions (adapted from SousaTrashBin/larp & wizard369op/wizardslop,
//! GPL-3.0-or-later). Copies stay in queue order. A transition can move to the start
//! of a batch only if no earlier copy in that batch needs the same texture in the
//! opposite state.

use windows::Win32::Graphics::Direct3D12::*;

use super::{FastMap, transition};
use crate::mips::Op;
use crate::texevents::{Hosted, Maker};

const SRC: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;
const DST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;

struct Texture<'a> {
    hosted: &'a Hosted,
    resource: &'a ID3D12Resource,
}

struct State {
    current: D3D12_RESOURCE_STATES,
    batch: usize,
}

impl State {
    fn new(current: D3D12_RESOURCE_STATES) -> Self {
        Self { current, batch: 0 }
    }

    fn conflicts(&self, batch: usize, needed: D3D12_RESOURCE_STATES) -> bool {
        self.batch == batch && self.current != needed
    }
}

/// One entry per upload or card copy. An upload has no source texture.
struct Transfer<T> {
    from: Option<usize>,
    into: usize,
    data: T,
}

type Change = (usize, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES);

fn batches<T>(
    states: &mut [State],
    work: &[Transfer<T>],
    mut emit: impl FnMut(&[Change], &[Transfer<T>]),
) {
    let mut changes = Vec::new();
    let mut first = 0;
    let mut batch = 1;
    for (i, step) in work.iter().enumerate() {
        if states[step.into].conflicts(batch, DST)
            || step.from.is_some_and(|f| states[f].conflicts(batch, SRC))
        {
            emit(&changes, &work[first..i]);
            changes.clear();
            first = i;
            batch += 1;
        }
        let mut mark = |index: usize, needed| {
            let s = &mut states[index];
            if s.current != needed {
                changes.push((index, s.current, needed));
                s.current = needed;
            }
            // Even a freshly made texture already in COPY_DEST must
            // finish its upload before the first read from it.
            s.batch = batch;
        };
        if let Some(f) = step.from {
            mark(f, SRC);
        }
        mark(step.into, DST);
    }
    if first < work.len() {
        emit(&changes, &work[first..]);
    }
}

/// Records into an open graphics list. The caller keeps the upload
/// buffers through submission and marks the returned textures drained
/// only once the list is on the queue.
pub(super) fn record<'a>(list: &ID3D12GraphicsCommandList, ops: &'a [Op]) -> Vec<&'a Hosted> {
    let mut textures = Vec::<Texture>::new();
    let mut states = Vec::new();
    let mut work = Vec::new();
    let mut index = FastMap::default();
    let indexed = ops.len() >= 64;
    let mut find = |hosted: &'a Hosted| {
        let key = std::ptr::from_ref(hosted) as usize;
        let found = if indexed {
            index.get(&key).copied()
        } else {
            textures.iter().position(|t| std::ptr::eq(t.hosted, hosted))
        };
        if found.is_some() {
            return found;
        }
        let resource = hosted.texture(Maker::Drain)?;
        let i = textures.len();
        textures.push(Texture { hosted, resource });
        states.push(State::new(if hosted.ready() { hosted.rest() } else { DST }));
        if indexed {
            index.insert(key, i);
        }
        Some(i)
    };
    for op in ops {
        match op {
            Op::Upload { into, .. } => {
                if let Some(into) = find(into) {
                    work.push(Transfer {
                        from: None,
                        into,
                        data: op,
                    });
                }
            }
            Op::Copy { from, into, .. } => {
                let (Some(f), Some(i)) = (find(from), find(into)) else {
                    continue;
                };
                if f == i {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| tracing::warn!("mips: skipped a copy onto the same texture"));
                    continue;
                }
                work.push(Transfer {
                    from: Some(f),
                    into: i,
                    data: op,
                });
            }
            Op::Shows { hosted, .. } => {
                // Even a handle with no copy must finish in its resting state.
                let _ = find(hosted);
            }
        }
    }

    let mut barriers = Vec::new();
    // SAFETY: an open list, resources borrowed from the live ops and
    // footprints/subresources checked by the mip queue. Copy locations
    // borrow their resource pointers only for the call.
    unsafe {
        let location = |i: usize, subresource| D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(textures[i].resource),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: subresource,
            },
        };
        batches(&mut states, &work, |changes, steps| {
            barriers.extend(
                changes
                    .iter()
                    .map(|&(i, a, b)| transition(textures[i].resource, a, b)),
            );
            if !barriers.is_empty() {
                list.ResourceBarrier(&barriers);
                barriers.clear();
            }
            for step in steps {
                match step.data {
                    Op::Upload { buffer, copies, .. } => {
                        for &(sub, footprint) in copies {
                            let from = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(buffer),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                    PlacedFootprint: footprint,
                                },
                            };
                            list.CopyTextureRegion(&location(step.into, sub), 0, 0, 0, &from, None);
                        }
                    }
                    Op::Copy { subresources, .. } => {
                        let f = step.from.unwrap();
                        for &(src, dst) in subresources {
                            list.CopyTextureRegion(
                                &location(step.into, dst),
                                0,
                                0,
                                0,
                                &location(f, src),
                                None,
                            );
                        }
                    }
                    Op::Shows { .. } => unreachable!(),
                }
            }
        });
        for (texture, state) in textures.iter().zip(states) {
            let rest = texture.hosted.rest();
            if state.current != rest {
                barriers.push(transition(texture.resource, state.current, rest));
            }
        }
        if !barriers.is_empty() {
            list.ResourceBarrier(&barriers);
        }
    }
    textures.into_iter().map(|t| t.hosted).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_copies_and_repeated_reads_share_one_barrier_call() {
        let rest = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let mut states = [
            State::new(rest),
            State::new(rest),
            State::new(rest),
            State::new(DST),
        ];
        let work = [
            Transfer { from: Some(0), into: 1, data: 1 },
            Transfer { from: None, into: 2, data: 2 },
            Transfer { from: Some(0), into: 3, data: 3 },
            Transfer { from: None, into: 1, data: 4 },
        ];
        let mut calls = 0;
        batches(&mut states, &work, |changes, steps| {
            calls += 1;
            assert_eq!(changes, [(0, rest, SRC), (1, rest, DST), (2, rest, DST)]);
            assert_eq!(steps.iter().map(|s| s.data).collect::<Vec<_>>(), [1, 2, 3, 4]);
        });
        assert_eq!(calls, 1);
        assert_eq!(states.map(|s| s.current), [SRC, DST, DST, DST]);
    }

    #[test]
    fn both_role_changes_split_even_when_the_first_upload_needs_no_transition() {
        let mut states = [State::new(DST), State::new(DST)];
        let work = [
            Transfer { from: None, into: 0, data: () },
            Transfer { from: Some(0), into: 1, data: () },
            Transfer { from: None, into: 0, data: () },
        ];
        let mut waves = Vec::new();
        batches(&mut states, &work, |changes, steps| {
            assert_eq!(steps.len(), 1);
            waves.push(changes.to_vec());
        });
        assert_eq!(waves, [vec![], vec![(0, DST, SRC)], vec![(0, SRC, DST)]]);
        batches::<()>(&mut states, &[], |_, _| panic!("no work"));
        assert_eq!(states.map(|s| s.current), [DST, DST]);
    }

    #[test]
    fn batched_transitions_match_ordered_copies() {
        let initial = [SRC, DST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE];
        for mut n in 0..9usize.pow(4) {
            let work: [_; 4] = std::array::from_fn(|data| {
                let (src, into) = (n % 9 / 3, n % 3);
                n /= 9;
                Transfer { from: (src != into).then_some(src), into, data }
            });
            let mut states = initial.map(State::new);
            let mut actual = initial;
            let mut next = 0;
            batches(&mut states, &work, |changes, steps| {
                for &(i, before, after) in changes {
                    assert_eq!(actual[i], before);
                    actual[i] = after;
                }
                for step in steps {
                    assert_eq!(step.data, next);
                    next += 1;
                    assert_eq!(actual[step.into], DST);
                    if let Some(f) = step.from {
                        assert_eq!(actual[f], SRC);
                    }
                }
            });
            assert_eq!(next, work.len());
            assert_eq!(states.map(|s| s.current), actual);
        }
    }
}
