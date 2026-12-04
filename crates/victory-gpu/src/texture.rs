//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;
pub(crate) mod hoist;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

static NEXT_CPU_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A texture's CPU-side staging buffer and mapping (`Mutex<Option<Arc<CpuStaging>>>`
/// in [`Staging`]: allocated on demand and released back to [`crate::pool`] once
/// pending GPU uploads finish).
pub(crate) struct CpuStaging {
    /// Unique monotonic identifier assigned to each `CpuStaging` allocation.
    id: u64,
    /// Whether at least one full [`Staging::detile`] pass has populated this buffer.
    populated: std::sync::atomic::AtomicBool,
    /// A buffer of its own, or the block [`StagingPiece`] is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    data: *mut u8,
    /// Non-zero when counted against `STAGED` (always dropped via `Drop`).
    counted_bytes: u64,
}

impl CpuStaging {
    fn new(
        buffer: ID3D12Resource,
        base: u64,
        piece: Option<crate::pool::StagingPiece>,
        data: *mut u8,
        counted_bytes: u64,
    ) -> Self {
        if counted_bytes != 0 {
            use std::sync::atomic::Ordering::Relaxed;
            STAGED[0].fetch_add(1, Relaxed);
            STAGED[1].fetch_add(counted_bytes, Relaxed);
        }
        Self {
            id: NEXT_CPU_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            populated: std::sync::atomic::AtomicBool::new(false),
            buffer,
            base,
            _piece: piece,
            data,
            counted_bytes,
        }
    }

    fn is_populated(&self) -> bool {
        self.populated.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl Drop for CpuStaging {
    fn drop(&mut self) {
        if self.counted_bytes != 0 {
            use std::sync::atomic::Ordering::Relaxed;
            STAGED[0].fetch_sub(1, Relaxed);
            STAGED[1].fetch_sub(self.counted_bytes, Relaxed);
        }
    }
}

// SAFETY: the upload buffer and its persistent mapping live while `CpuStaging` does.
unsafe impl Send for CpuStaging {}
unsafe impl Sync for CpuStaging {}

/// Cloned handle to an acquired [`CpuStaging`] passed from planning to prelude recording.
#[derive(Clone)]
pub(crate) struct StagedCpu(Arc<CpuStaging>);

/// Fence-safety guard holding a [`CpuStaging`] alive while GPU work is pending
/// and releasing `Staging::cpu` once the last in-flight upload finishes.
pub(crate) struct UploadGuard {
    staging: Arc<Staging>,
    cpu: Arc<CpuStaging>,
}

impl UploadGuard {
    fn staged(&self) -> StagedCpu {
        StagedCpu(self.cpu.clone())
    }

    fn cpu(&self) -> &CpuStaging {
        &self.cpu
    }
}

impl Drop for UploadGuard {
    fn drop(&mut self) {
        let prev = self
            .staging
            .pending_uploads
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        debug_assert!(prev > 0, "Staging::pending_uploads underflow");
        if prev == 1 {
            self.staging.release_cpu_if_idle();
        }
    }
}

fn is_movie_plane_layout(
    on_demand: bool,
    desc: &victory_formats::texture::Desc,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
    !on_demand
        && desc.dimension == victory_formats::texture::Dimension::Tex2d
        && desc.swizzle.0 == 0
        && desc.depth == 1
        && desc.mips == 1
        && desc.samples == 1
        && footprints.len() == 1
        && footprints[0].Offset == 0
        && footprints[0].Footprint.Format == DXGI_FORMAT_R8_UNORM
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// The staging buffer and its mapping: released post-upload once idle and
    /// re-acquired lazily if the texture is modified and uploaded again.
    cpu: Mutex<Option<Arc<CpuStaging>>>,
    /// Number of recorded/in-flight uploads whose fence has not completed yet.
    pending_uploads: std::sync::atomic::AtomicU32,
    /// Title resource handle stored as `usize` for diagnostic buffer naming.
    resource: usize,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// Recorded for a one-shot decoration bake (`BAKING`): submission-time
    /// refresh must wait for title memory to stop remapping
    /// (`title_memory_reading`) instead of taking `no_wait()` /
    /// `refresh_unlocked()` or the 30-frame partial-read throttle.
    exact: std::sync::atomic::AtomicBool,
    /// Bitmask of mip levels (< 32) whose slice in this staging buffer has been
    /// written with detiled data (starts at 0 because fresh/reused staging
    /// memory is zero-initialized). Avoids redundant `linear.fill(0)` on
    /// unheld levels that have never been written.
    written_mips: std::sync::atomic::AtomicU32,
}

/// Whether an unheld staging slice for `mip` may contain previously written
/// detiled data that must be cleared back to zero.
fn should_zero_unheld_mip(written_mips: u32, mip: u32) -> bool {
    mip < 32 && written_mips & (1 << mip) != 0
}

/// Computes the next `written_mips` mask after writing `written_now` and clearing
/// `zeroed_now`.
fn update_written_mips(prev: u32, written_now: u32, zeroed_now: u32) -> u32 {
    (prev & !zeroed_now) | written_now
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
    /// `CpuStaging::id` this refresh state was synchronized against (`0` before any).
    cpu_id: u64,
    /// Linear planes the CPU writes ([`Staging::movie_plane`]): the digest of
    /// the memory at the last asking ([`Staging::plane_unchanged`]), the frame
    /// of that asking and what it found, how many askings in a row found it
    /// changed, and the frame until which it is taken as changing unasked.
    plane: Option<Digest>,
    plane_frame: u64,
    plane_same: bool,
    plane_changes: u32,
    plane_trust_until: u64,
}

impl Last {
    /// Clears stale detile/watch tracking when a new or unpopulated [`CpuStaging`]
    /// is installed so the next refresh always hashes and detiles into it.
    fn reset_for_new_cpu(&mut self, cpu_id: u64) {
        self.hash = None;
        self.asked = 0;
        self.partial = None;
        self.hot_until = 0;
        self.cpu_id = cpu_id;
    }
    /// Returns whether a linear plane's memory still matches the last committed
    /// upload digest without mutating `self.plane` so unsubmitted or failed
    /// `plane_upload` attempts cannot poison subsequent frames.
    ///
    /// If the plane already missed earlier in `frame`, subsequent checks in the
    /// same frame reuse `false` so every list uploads it. If the earlier check
    /// in `frame` found it unchanged, re-sampling catches any mid-frame write
    /// immediately rather than skipping a list on stale bytes.
    fn plane_is_unchanged(&mut self, frame: u64, sample: impl FnOnce() -> Digest) -> bool {
        if frame < self.plane_trust_until {
            return false;
        }
        if self.plane.is_some() && self.plane_frame == frame && !self.plane_same {
            return false;
        }
        let now = sample();
        let same = self.plane == Some(now);
        self.plane_frame = frame;
        self.plane_same = same;
        if same {
            self.plane_changes = 0;
        }
        same
    }

    /// Returns whether commits on `frame` should hash a snapshot for
    /// subsequent skip checks (false while inside a video trust window).
    fn wants_plane_digest(&self, frame: u64) -> bool {
        frame >= self.plane_trust_until
    }

    /// Commits `sample` as the digest of a filled/submitted linear plane upload.
    /// Four consecutive changing commits enter a 30-frame video trust window and
    /// clear the stored digest so expiry cannot match pre-window contents.
    fn commit_plane_uploaded(&mut self, frame: u64, sample: Option<Digest>) {
        const VIDEO: u32 = 4;
        const TRUST: u64 = 30;
        if frame < self.plane_trust_until {
            self.plane = None;
            self.plane_frame = frame;
            self.plane_same = false;
            return;
        }
        let Some(now) = sample else {
            self.plane = None;
            self.plane_frame = frame;
            self.plane_same = false;
            self.plane_changes = 0;
            return;
        };
        let changed = self.plane.is_some_and(|prev| prev != now);
        self.plane_frame = frame;
        self.plane_same = false;
        if changed {
            self.plane_changes += 1;
            if self.plane_changes >= VIDEO {
                self.plane_changes = 0;
                self.plane_trust_until = frame + TRUST;
                self.plane = None;
                return;
            }
        } else {
            self.plane_changes = 0;
        }
        self.plane = Some(now);
    }
}

/// Whether a linear plane the CPU writes is uploaded again only when its
/// memory changed (`VICTORY_PLANE_SAME=0`: by every list that uses it, every
/// frame, as before). Every single-level linear R8 texture counts as such a
/// plane, avoiding redundant full-plane upload staging copies when the plane
/// contents have not changed since the last frame.
fn plane_same() -> bool {
    crate::toggled!("VICTORY_PLANE_SAME")
}

/// Since the start: uploads of linear CPU-written planes recorded, uploads
/// skipped because memory had not changed, and skipped bytes.
static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `VICTORY_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

const DEFAULT_HASH_EVERY: u64 = 8;

/// Parses `VICTORY_TEXTURE_HASH_EVERY`, defaulting to `8` and rejecting zero or invalid values.
fn parse_hash_every(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_HASH_EVERY)
}

/// Returns the frame cadence for fallback hashes on guard-monitored textures.
fn hash_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        parse_hash_every(std::env::var("VICTORY_TEXTURE_HASH_EVERY").ok().as_deref())
    })
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    let first = list.first_use(placed as usize);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`VICTORY_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, exact refreshes (for a bake) that found
/// the runtime remapping title memory ([`exact_unlocked`]): read whole
/// through the kernel without waiting, and those that had to wait (a page
/// was not there).
pub(crate) static EXACT_UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether an exact refresh (the uploads before a bake, `BAKING`) that
/// finds the runtime remapping title memory first reads the texture whole
/// through the kernel, and waits for the remapping to end only if a page of
/// it is not there (`VICTORY_EXACT_NO_WAIT=0`: it always waits, as before).
/// A read through the kernel that succeeds got every byte as title memory
/// holds it at that moment, which is what waiting gave; it fails, rather
/// than reading something else, where a page is away. Waiting made the
/// texture refreshes of a cutscene second 866 ms a frame, 808 of them
/// waiting for title memory to hold still (diag run of 2026-11-26 15:58,
/// with `VICTORY_TEXTURE_NO_WAIT=1`, where only exact refreshes wait).
fn exact_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_NO_WAIT").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        // `CpuStaging::drop` handles `STAGED` decrementing automatically.
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::residency::headroom());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            let held = if s.has_cpu() { s.bytes } else { 0 };
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(held, Relaxed);
            went += 1;
            bytes += held;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// Snapshots the set of host-written texture pointers under a single lock so
/// periodic sweeps avoid re-acquiring `HOST_WRITTEN` per resource.
pub(crate) fn host_written_snapshot()
-> std::collections::HashSet<usize, std::hash::BuildHasherDefault<crate::host::AddressHash>> {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|set| set.iter().copied().collect())
        .unwrap_or_default()
}

/// The title's textures in use (staging created, not yet released), indexed
/// by title start address `(start, resource)` and per-resource start map
/// (ported from `SandBar-developer/VIctory-SandBar` `e414204`, GPL-3.0).
#[allow(clippy::type_complexity)]
static LIVE: Mutex<(
    std::collections::BTreeSet<(usize, usize)>,
    Option<HashMap<usize, usize>>,
)> = Mutex::new((std::collections::BTreeSet::new(), None));

fn live_add_to(
    set: &mut std::collections::BTreeSet<(usize, usize)>,
    starts: &mut Option<HashMap<usize, usize>>,
    resource: usize,
    start: usize,
) {
    if let Some(old) = starts
        .get_or_insert_with(HashMap::new)
        .insert(resource, start)
    {
        set.remove(&(old, resource));
    }
    set.insert((start, resource));
}

fn live_remove_from(
    set: &mut std::collections::BTreeSet<(usize, usize)>,
    starts: &mut Option<HashMap<usize, usize>>,
    resource: usize,
) {
    if let Some(start) = starts.as_mut().and_then(|m| m.remove(&resource)) {
        set.remove(&(start, resource));
    }
}

fn live_add(resource: usize, start: usize) {
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let (set, starts) = &mut *live;
    live_add_to(set, starts, resource, start);
}

fn live_remove(resource: usize) {
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let (set, starts) = &mut *live;
    live_remove_from(set, starts, resource);
}

/// Start address of the first live texture above `address` and strictly below
/// `limit`: bounds vertex stream loose-memory windows so they do not span into
/// adjacent title textures (`crate::shadow::find_stream`).
pub(crate) fn next_texture_after(address: usize, limit: usize) -> Option<usize> {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    next_after(&live.0, address, limit)
}

fn next_after(
    set: &std::collections::BTreeSet<(usize, usize)>,
    address: usize,
    limit: usize,
) -> Option<usize> {
    if address >= limit {
        return None;
    }
    set.range((address.saturating_add(1), 0)..)
        .next()
        .map(|&(start, _)| start)
        .filter(|&start| start < limit)
}

#[cfg(test)]
pub(crate) fn test_live_add(resource: usize, start: usize) {
    live_add(resource, start);
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    {
        let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = map.as_mut() {
            map.remove(&resource);
        }
        live_remove(resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`VICTORY_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed: four
/// lanes of folded multiplications over 64 bytes at a time. (Not a
/// cryptographic one, which took 0.27 ms a megabyte, four times the detiling
/// it was to spare; nobody makes up textures to collide.)
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let word = |b: &[u8]| {
        let mut w = [0; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    };
    let mut lanes = [K[0], K[1], K[2], K[3]];
    let mut step = |block: &[u8; 64]| {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = word(&block[16 * i..16 * i + 8]);
            let b = word(&block[16 * i + 8..16 * i + 16]);
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    };
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        step(block.try_into().unwrap_or(&[0; 64]));
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After victory-amd 4436f8f1.)
/// Whether `list` has recorded [`upload_from`]'s upload of `resource`
/// from level `first` (or been asked to: see [`UPLOAD_STAGED`]).
pub(crate) fn upload_listed(list: &HostList, resource: This, first: u32) -> bool {
    let first = if crate::resource::held_only() || crate::tiles::wanted() { first } else { 0 };
    list.used(upload_key(resource, first))
}

/// The key [`upload_from`] asks `HostList::first_use` with.
fn upload_key(resource: This, first: u32) -> usize {
    1 << 63 | (resource as usize) << 4 | first as usize & 15
}

thread_local! {
    /// Set by [`upload_from`] when it found or made the texture's staging
    /// buffer (its upload is recorded or checked at submission): for a
    /// caller that must know the upload happened.
    pub(crate) static UPLOAD_STAGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let first = if crate::resource::held_only() || crate::tiles::wanted() { first } else { 0 };
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too.
    if !list.first_use(upload_key(resource, first)) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let texture = &copy.texture;
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    UPLOAD_STAGED.set(true);
    use std::sync::atomic::Ordering::Relaxed;
    let baking = BAKING.get();
    if baking {
        staging.exact.store(true, Relaxed);
    }
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    // The video decoder cycles CPU-written linear plane buffers. Keep a
    // dedicated per-list upload buffer through the list's GPU fence so
    // concurrent frames never overwrite each other or stall on staging hashes.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.rows[0] as usize;
        // Its memory is what it was when a list last filled its upload:
        // the host copy already holds these bytes.
        if plane_same()
            && staging.uploaded.load(Relaxed)
            && !staging.dirty.load(Relaxed)
            && staging.plane_unchanged()
        {
            let n = PLANES[1].fetch_add(1, Relaxed) + 1;
            PLANES[2].fetch_add(bytes as u64, Relaxed);
            if n == 1 || n.is_multiple_of(20_000) {
                tracing::info!(
                    left_out = n,
                    mb = PLANES[2].load(Relaxed) >> 20,
                    uploaded = PLANES[0].load(Relaxed),
                    "linear planes the CPU writes: uploads left out as their memory had not changed (VICTORY_PLANE_SAME=0: all made)"
                );
            }
            return;
        }
        PLANES[0].fetch_add(1, Relaxed);
        let plane = staging.clone();
        let Some(source) = list.plane_upload(bytes as u64, (at, len), move |dst| {
            let want = plane_same() && plane.wants_plane_digest();
            let snap = fill_plane(&plane.layout, at, len, dst, bytes, pitch, want);
            if plane_same() {
                plane.commit_plane_uploaded(snap);
            }
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            return;
        };
        record_upload(list, resource, texture, &staging, &source, 0);
        let uploaded_flag = staging.clone();
        let sent_copy = copy.clone();
        list.defer_host(move || {
            uploaded_flag.uploaded.store(true, std::sync::atomic::Ordering::Release);
            uploaded_flag.dirty.store(false, Relaxed);
            sent_copy.note_sent();
        });
        return;
    }
    // When GPU detiling is enabled and the upload already fits the card ring,
    // detile on the GPU (unless we hit the unchanged fast skip below).
    if crate::detile::on() && crate::detile::ready() {
        if !baking && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            list.defer_texture(staging);
            return;
        }
        let routed = route(
            &staging,
            || crate::detile::reserve(&staging.layout, &staging.subs(), staging.read as u64, staging.bytes),
            || {
                let host = host()?;
                // SAFETY: live host texture.
                let d = unsafe { texture.GetDesc() };
                allocate_cpu_staging(host, staging.bytes, staging.resource, &d)
            },
        );
        match routed {
            Route::Card(upload) => {
                upload_on_card(list, resource, &copy, staging, upload);
                return;
            }
            Route::Nothing => return,
            Route::Cpu => {}
        }
    }
    // With `VICTORY_PRELUDE_UPLOADS=1`: whether to upload is decided when
    // the list is submitted, after the check that refreshes the staging
    // buffer, and the copy goes on the list's prelude ([`PreludeUpload`]).
    // (`VICTORY_THIN_UPLOAD_ORDER` takes this path too so uploads a texture pass
    // records can be claimed by the next submission ahead of lists that read them.)
    if (prelude_uploads() || hoist::on()) && !baking {
        if no_wait() && fill_unlocked() {
            let there = match picking {
                Some(there) if there != u64::MAX => there,
                _ => mapped_bytes(staging.memory, staging.read),
            };
            staging.expected.store(there, Relaxed);
        }
        let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
        let hoisted = (hoist::on() && crate::descriptor::IN_TEXTURE_PASS.get())
            .then(|| Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let upload = PreludeUpload { staging, copy, on_demand, hoisted };
        if upload.hoisted.is_some() {
            hoist::push(upload.clone());
        }
        list.defer_prelude_upload(upload);
        return;
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). During a one-shot bake we
    // always record the copy so any change found at submission lands in
    // VRAM before the bake draw executes.
    if !baking
        && staging.uploaded.load(std::sync::atomic::Ordering::Acquire)
        && !staging.dirty.load(std::sync::atomic::Ordering::Acquire)
    {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        staging.release_cpu_if_idle();
        list.defer_texture(staging);
        return;
    }
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    let guard = match staging.prepare_direct_upload_for_texture(texture) {
        DirectUpload::Ready(guard) => guard,
        DirectUpload::Unpopulated => {
            list.defer_texture(staging);
            return;
        }
        DirectUpload::OutOfMemory => return,
    };
    let cpu = guard.cpu();
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    record_upload(list, resource, texture, &staging, &cpu.buffer, cpu.base);
    list.hold(Box::new(guard));
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        let sent_copy = copy.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, std::sync::atomic::Ordering::Release);
            staging.dirty.store(false, Relaxed);
            sent_copy.note_sent();
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run.
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(staging);
        // Then what the list's copy puts in the host copy is known.
        list.defer_host(move || noted.note_held());
        return;
    };
    list.defer_texture(staging.clone());
    list.defer_host(move || {
        let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
        staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64);
        }
    });
}

/// Whether title textures that lists sample are uploaded on each list's
/// prelude at submission, when the check that refreshes the staging buffer
/// has run, if it changed or was never uploaded (`VICTORY_PRELUDE_UPLOADS=1`;
/// off: the list records the upload when it samples the texture, if the
/// staging buffer was changed then, as before; bakes and movie planes keep
/// that either way).
///
/// Ported from Belobug/VIctory-Belobug-AMD 5d6bd84 ("Upload title textures
/// in submission prelude to fix frame-order & flickering"), where it is the
/// only way. Recorded when the list samples a texture, an upload is left out
/// if the staging buffer held what the host copy holds at that moment; the
/// check at submission may then find the memory changed and detile it, and
/// only the next list that samples the texture uploads that: a frame late
/// when every list of the frame was recorded before the check (a ring of
/// video buffers then shows an old picture, a texture streamed in shows the
/// last one for a frame). Decided at submission, the copy takes what the
/// check found, in the submission that samples it. A candidate of the
/// flicker at scene loads (analysis 6.12).
pub(crate) fn prelude_uploads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_UPLOADS").is_some_and(|v| v == "1"))
}

/// Whether the prelude of the list being submitted records the upload into
/// a host texture ([`PreludeUpload::finish_refresh`]): `Some(first upload)`
/// when it was never uploaded or its staging buffer was detiled since the
/// last upload; `None` when the host texture holds what the staging buffer
/// holds. (Ported from Belobug/VIctory-Belobug-AMD 5d6bd84.)
fn claim_upload(uploaded: &std::sync::atomic::AtomicBool, dirty: &std::sync::atomic::AtomicBool) -> Option<bool> {
    use std::sync::atomic::Ordering::AcqRel;
    let was_uploaded = uploaded.swap(true, AcqRel);
    let was_dirty = dirty.swap(false, AcqRel);
    (!was_uploaded || was_dirty).then_some(!was_uploaded)
}

/// A title texture a list samples, its upload decided at the list's
/// submission ([`prelude_uploads`]): its staging buffer, its host copy (both
/// held by the list until it is reset), and its levels on demand. (Ported
/// from Belobug/VIctory-Belobug-AMD 5d6bd84, without its texture store's
/// prefill, which this tree does not have.)
#[derive(Clone)]
pub(crate) struct PreludeUpload {
    staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    on_demand: Option<crate::resource::OnDemand>,
    /// Recorded by a texture pass and queued for the next submission ([`hoist`]).
    hoisted: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl PreludeUpload {
    /// The staging buffer, for the submission's check (`Step::Texture`).
    pub(crate) fn staging(&self) -> Arc<Staging> {
        self.staging.clone()
    }

    /// Marks that a submission claimed this upload ahead through [`hoist`].
    pub(crate) fn note_hoisted(&self) {
        if let Some(hoisted) = &self.hoisted {
            hoisted.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether a submission claimed this upload ahead through [`hoist`].
    pub(crate) fn was_hoisted(&self) -> bool {
        self.hoisted.as_ref().is_some_and(|h| h.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// On the submitting thread, once the check that refreshes the staging
    /// buffer has run for this submission: `Some((cpu, first_upload))` if the
    /// list's prelude records the copy into the host texture, holding an
    /// [`UploadGuard`] on `list` until its GPU fence completes.
    pub(crate) fn finish_refresh(&self, list: &HostList) -> Option<(StagedCpu, bool)> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some((guard, first_upload)) = self.staging.prepare_prelude_upload(|| {
            let host = host()?;
            // SAFETY: live host texture.
            let d = unsafe { self.copy.texture.GetDesc() };
            allocate_cpu_staging(host, self.staging.bytes, self.staging.resource, &d)
        }) else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        };
        let cpu = guard.staged();
        self.copy.note_sent();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        // A host copy that took the place of one with fewer levels: the slots
        // that show that one are made again once this upload has run.
        if self.staging.first == self.staging.level0 && self.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
        }
        // Levels on demand (`crate::tiles`): the held levels the staging
        // buffer holds as the title's are given the card's memory before the
        // prelude copies into them; else what the host copy now holds is
        // noted.
        match &self.on_demand {
            Some(on_demand) => {
                let waiting = on_demand.uploaded(self.staging.detiled.load(Relaxed), self.staging.memory as u64);
                self.staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
                // A texture picked by index has no staging buffer after this
                // upload: its slots are made due again by the texture pass.
                if waiting {
                    crate::descriptor::host::levels_waiting(self.staging.memory as u64);
                }
            }
            None => self.staging.note_held(),
        }
        list.hold(Box::new(guard));
        Some((cpu, first_upload))
    }

    /// Records the copy of `cpu` into the host texture on
    /// `list` (the prelude), with the host texture in copy destination state.
    pub(crate) fn record_with(&self, list: &ID3D12GraphicsCommandList, cpu: &StagedCpu) {
        let texture = &self.copy.texture;
        let cpu = &cpu.0;
        let held = self
            .staging
            .on_demand
            .then(|| self.staging.detiled.load(std::sync::atomic::Ordering::Relaxed));
        let backed = self.on_demand.as_ref().and_then(|od| od.tiled()).map(crate::tiles::Tiled::backed_mask);
        // `UploadGuard` attached in `finish_refresh` keeps `cpu` alive until `list` resets.
        for (i, footprint) in self.staging.footprints.iter().enumerate() {
            let mip = self.staging.part(i).0;
            if !should_copy_subresource(held, backed, mip) {
                continue;
            }
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: self.staging.first - self.staging.level0 + i as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&cpu.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: cpu.base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

fn should_copy_subresource(held: Option<u32>, backed: Option<u32>, mip: u32) -> bool {
    if mip >= 32 {
        return true;
    }
    if let Some(held) = held
        && held & (1 << mip) == 0
    {
        return false;
    }
    if let Some(backed) = backed
        && backed & (1 << mip) == 0
    {
        return false;
    }
    true
}

/// Emits an aliasing barrier before the first upload into a pooled block texture.
fn aliasing_barrier(list: &HostList, texture: &ID3D12Resource, uploaded: &std::sync::atomic::AtomicBool) {
    if !uploaded.load(std::sync::atomic::Ordering::Relaxed) && crate::pool::is_pooled(texture) {
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
                }),
            },
        };
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[aliasing]) };
    }
}

fn record_upload(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    staging: &Staging,
    source: &ID3D12Resource,
    base: u64,
) {
    const COPY_DEST: u32 = 0x400;
    if crate::descriptor::host::show_uploaded()
        && let Some(copy) = crate::resource::made_copy(resource)
    {
        list.defer_host(move || {
            copy.uploaded_in
                .fetch_min(crate::host::submissions().0, std::sync::atomic::Ordering::AcqRel);
        });
    }
    // A texture cut from a block may lie where another did: what the card
    // holds of that one is done with before the first upload into this one.
    aliasing_barrier(list, texture, &staging.uploaded);
    crate::list::ensure_state(list, resource, COPY_DEST);
    // The staging/plane upload buffer lives until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (source.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + base + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

fn fill_plane(
    layout: &victory_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
    want_digest: bool,
) -> Option<Digest> {
    // SAFETY: the list owns this full upload allocation until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    let mip = &layout.mips[0];
    let straight = mip.offset == 0
        && mip.pitch as usize * layout.desc.element_bytes as usize == pitch
        && bytes <= len;
    let write_from = |src: &[u8], out: &mut [u8]| {
        if straight {
            out.copy_from_slice(&src[..out.len()]);
            Ok(())
        } else {
            layout.detile(src, 0, 0, out, pitch, out.len())
        }
    };
    let lockless = !crate::asked_for!("VICTORY_PLANE_PIN");
    if want_digest {
        return with_read(len, |read| {
            if !lockless || !crate::host::read_into(at as *const _, read) {
                let _pin = crate::watch::title_memory_reading();
                crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
            }
            if let Err(error) = write_from(read, out) {
                out.fill(0);
                once!("could not copy the linear plane into the list's upload buffer: {error:?}");
                return None;
            }
            Some(digest(read))
        });
    }
    // First without the runtime's lock on its mappings: a read that has every
    // page reads the plane's bytes safely, and one that misses a page fails and
    // retries below with the mapping lock held, avoiding submitting-thread waits
    // behind XMemMapPhysicalPages.
    // `VICTORY_PLANE_PIN=1`: always take the lock first, as before.
    if lockless {
        let read = if straight {
            crate::host::read_into(at as *const _, out)
        } else {
            with_read(len, |read| {
                crate::host::read_into(at as *const _, read)
                    && layout.detile(read, 0, 0, out, pitch, bytes).is_ok()
            })
        };
        if read {
            return None;
        }
    }
    let _pin = crate::watch::title_memory_reading();
    if straight && crate::host::read_into(at as *const _, out) {
        return None;
    }
    with_read(len, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        if let Err(error) = write_from(read, out) {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
    None
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other; so does an upload recorded and not yet submitted.
pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for level in (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, level, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

fn judgement_at(memory: *const u8, size: u64) -> [u64; 2] {
    let start = memory as u64;
    let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
    let limit = crate::descriptor::host::next_start(start, start.saturating_add(size))
        .map_or(u64::MAX, |at| at - start);
    [first, limit]
}

fn held_levels_of(
    layout: &victory_formats::texture::Layout,
    memory: *const u8,
    [first, limit]: [u64; 2],
) -> u32 {
    let mips = &layout.mips;
    if layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
        return u32::MAX;
    }
    let tail = (layout.first_tail_mip as usize).min(mips.len());
    let there = |from: u64, to: u64| {
        to > from && to <= limit && committed(memory.wrapping_add(from as usize), (to - from) as usize)
    };
    let mut held = 0u32;
    for (level, m) in mips.iter().enumerate().take(tail) {
        let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
        if level as u64 >= first && there(m.offset, end) {
            held |= 1 << level;
        }
    }
    if tail < mips.len() && there(0, layout.alignment.min(layout.slice_size)) {
        for level in tail..mips.len() {
            if level as u64 >= first {
                held |= 1 << level;
            }
        }
    }
    held
}

/// First mip level that an `on_demand` staging buffer needs to cover,
/// skipping unheld and capped coarse levels. Returns the smallest mip
/// when no pages are committed (`held == 0`).
fn on_demand_first(
    layout: &victory_formats::texture::Layout,
    memory: *const u8,
    requested: u32,
    judged: [u64; 2],
    max_dim: Option<u32>,
) -> u32 {
    let last = layout.mips.len().saturating_sub(1) as u32;
    let held = crate::tiles::cap_levels(
        held_levels_of(layout, memory, judged),
        u64::from(layout.desc.width),
        layout.desc.height,
        layout.mips.len(),
        layout.first_tail_mip as usize,
        max_dim,
    );
    let lowest = if held == 0 {
        last
    } else {
        held.trailing_zeros().min(last)
    };
    requested.max(lowest).min(last)
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        judgement_at(self.memory, self.layout.size)
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, judged: [u64; 2]) -> u32 {
        held_levels_of(&self.layout, self.memory, judged)
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash));
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        let _ = self.refresh_noted_short();
    }

    /// Like [`Staging::refresh`], returning `true` when the refresh already
    /// queued a [`crate::descriptor::host::read_short`] retry.
    pub(crate) fn refresh_noted_short(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let (read, short_noted) = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
        short_noted
    }

    fn movie_plane(&self) -> bool {
        is_movie_plane_layout(self.on_demand, &self.layout.desc, &self.footprints)
    }

    /// Whether a linear plane's memory ([`Staging::movie_plane`]) matches the
    /// digest committed by an earlier filled upload ([`plane_same`]).
    fn plane_unchanged(&self) -> bool {
        let frame = crate::frame::current();
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        last.plane_is_unchanged(frame, || {
            let (at, len) = self.memory();
            with_title(at as *const u8, len, digest)
        })
    }

    /// Whether commits on the current frame should capture a snapshot digest.
    fn wants_plane_digest(&self) -> bool {
        let frame = crate::frame::current();
        self.last
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wants_plane_digest(frame)
    }

    /// Commits a linear plane upload's snapshot digest once its fill runs for
    /// submission.
    fn commit_plane_uploaded(&self, sample: Option<Digest>) {
        let frame = crate::frame::current();
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        last.commit_plane_uploaded(frame, sample);
    }

    /// Returns `(bytes_read, short_noted)` where `short_noted` is `true` if
    /// [`crate::descriptor::host::read_short`] was already called for this refresh.
    fn refresh_now(&self) -> (usize, bool) {
        let whole = std::time::Instant::now();
        let (read, short_noted) = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        (read, short_noted)
    }

    fn refresh_timed(&self) -> (usize, bool) {
        let size = self.read;
        let start = self.memory as usize;
        let end = start.saturating_add(size);
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        if let Some(cpu) = self.current_cpu()
            && (last.cpu_id != cpu.id || !cpu.is_populated())
        {
            last.reset_for_new_cpu(cpu.id);
        }
        // Defer texture uploads while an overlapping streaming write is active
        // or races with the read (`VICTORY_COMING_WAITS`; ported from
        // `ReTerryDavis/ReVIctory` `cac3d3c`, GPL-3.0).
        if crate::ds_hold::coming_waits() && crate::ds_hold::active(start, end) {
            crate::ds_hold::RACES_DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start as u64);
            return (0, true);
        }
        let coming_before = crate::ds_hold::write_seq();
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        let raced_coming = |last: &mut Last| -> bool {
            if crate::ds_hold::coming_waits() && crate::ds_hold::active_or_raced_since(start, end, coming_before) {
                crate::ds_hold::RACES_DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                last.asked = 0;
                if exact {
                    self.exact.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                crate::descriptor::host::read_short(start as u64);
                true
            } else {
                false
            }
        };
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && last.hash.is_some() {
            return (0, false);
        }
        if !alone && let Some((now, changed)) = waited(1, || crate::watch::writes_since(start, start + size, false, last.asked)) {
            if !exact && last.asked != 0 && !changed {
                return (0, false);
            }
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            let mut raced = false;
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                if raced_coming(last) {
                    raced = true;
                    return;
                }
                if let Some(cpu_id) = self.detile(read) {
                    last.cpu_id = cpu_id;
                }
            });
            if raced {
                return (0, true);
            }
            crate::descriptor::host::read_all(start as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return (size, false);
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        if !alone
            && *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, changed)) = waited(1, || crate::watch::writes_since(start, start + size, true, last.asked))
        {
            let unwritten = last.asked != 0 && !changed;
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(hash_every());
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            if !exact && unwritten && !turn && !hot {
                return (0, false);
            }
            blind = unwritten;
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size, coming_before);
            };
            mapped
        } else if exact && exact_unlocked() {
            match crate::watch::title_memory_reading_now() {
                Some(mapped) => mapped,
                None => match self.refresh_exact_unlocked(last, size, coming_before) {
                    ExactUnlocked::Read { changed } => {
                        if changed {
                            found_blind(last);
                        }
                        return (size, false);
                    }
                    ExactUnlocked::Raced => return (0, true),
                    ExactUnlocked::Missing => waited(2, crate::watch::title_memory_reading),
                },
            }
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if !exact && last.partial.is_some_and(|at| frame < at + 30) {
                return (0, false);
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let mut raced = false;
            let mut all_zero = false;
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                if raced_coming(last) {
                    last.partial = None;
                    raced = true;
                    return false;
                }
                let hash = digest(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) {
                    all_zero = true;
                    return false;
                }
                if let Some(cpu_id) = self.detile(read) {
                    last.cpu_id = cpu_id;
                }
                true
            });
            if raced {
                return (0, true);
            }
            if !all_zero {
                crate::descriptor::host::read_all(start as u64);
            }
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            return (size, false);
        }
        // (A texture with pages in views the runtime keeps in its books
        // alone, `VICTORY_SOFT_VIEWS`, has no memory to read in place: its
        // bytes come from the pages, through the copy. `_mapped` is held: no
        // view becomes one of those before the read in place below is done.)
        if through_copy() || !crate::watch::soft_runs(start, size).is_empty() {
            return with_title(self.memory, size, |tiled| {
                if raced_coming(last) {
                    return (0, true);
                }
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    crate::descriptor::host::read_all(start as u64);
                    return (size, false);
                }
                last.hash = Some(hash);
                found_blind(last);
                if let Some(cpu_id) = self.detile(tiled) {
                    last.cpu_id = cpu_id;
                }
                crate::descriptor::host::read_all(start as u64);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                (size, false)
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        if raced_coming(last) {
            return (0, true);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.hash == Some(hash) {
            crate::descriptor::host::read_all(start as u64);
            return (size, false);
        }
        let cpu_id = self.detile(tiled);
        if raced_coming(last) {
            last.hash = None;
            if let Some(cpu) = self.current_cpu() {
                cpu.populated.store(false, std::sync::atomic::Ordering::Release);
            }
            return (0, true);
        }
        last.hash = Some(hash);
        found_blind(last);
        if let Some(cpu_id) = cpu_id {
            last.cpu_id = cpu_id;
        }
        crate::descriptor::host::read_all(start as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        (size, false)
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns `(bytes_read, short_noted)`.
    fn refresh_unlocked(&self, last: &mut Last, size: usize, coming_before: u64) -> (usize, bool) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let start = self.memory as usize;
        let end = start.saturating_add(size);
        let mut raced = false;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            if crate::ds_hold::coming_waits() && crate::ds_hold::active_or_raced_since(start, end, coming_before) {
                crate::ds_hold::RACES_DEFERRED.fetch_add(1, Relaxed);
                raced = true;
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                if let Some(cpu_id) = self.detile(read) {
                    last.cpu_id = cpu_id;
                }
            }
            true
        });
        if raced {
            last.asked = 0;
            crate::descriptor::host::read_short(start as u64);
            return (0, true);
        }
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            crate::descriptor::host::read_all(start as u64);
            (size, false)
        } else if last.hash.is_none() && !self.uploaded.load(Acquire) && fill_unlocked() {
            self.fill(last, size, coming_before)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            (0, false)
        }
    }

    /// An exact refresh (for a bake) that finds the runtime remapping
    /// title memory ([`exact_unlocked`]): the texture is read whole through
    /// the kernel, which needs no lock and fails if a page of it is not
    /// there; read, it is what title memory holds now, as a read under the
    /// lock would be.
    fn refresh_exact_unlocked(&self, last: &mut Last, size: usize, coming_before: u64) -> ExactUnlocked {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as usize;
        let end = start.saturating_add(size);
        let mut changed = false;
        let mut raced = false;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            if crate::ds_hold::coming_waits() && crate::ds_hold::active_or_raced_since(start, end, coming_before) {
                crate::ds_hold::RACES_DEFERRED.fetch_add(1, Relaxed);
                raced = true;
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                if let Some(cpu_id) = self.detile(read) {
                    last.cpu_id = cpu_id;
                }
                changed = true;
            }
            true
        });
        if raced {
            last.asked = 0;
            self.exact.store(true, Relaxed);
            crate::descriptor::host::read_short(start as u64);
            return ExactUnlocked::Raced;
        }
        EXACT_UNLOCKED[usize::from(!read)].fetch_add(1, Relaxed);
        if read {
            crate::descriptor::host::read_all(start as u64);
            ExactUnlocked::Read { changed }
        } else {
            ExactUnlocked::Missing
        }
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize, coming_before: u64) -> (usize, bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let end = (self.memory as usize).saturating_add(size);
        let mut there = 0;
        let mut raced = false;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = crate::host::read_there(self.memory, read) as u64;
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                crate::watch::change_over();
            }
            if crate::ds_hold::coming_waits() && crate::ds_hold::active_or_raced_since(self.memory as usize, end, coming_before) {
                crate::ds_hold::RACES_DEFERRED.fetch_add(1, Relaxed);
                raced = true;
                return 0;
            }
            if got != 0 {
                last.hash = Some(digest(read));
                if let Some(cpu_id) = self.detile(read) {
                    last.cpu_id = cpu_id;
                }
            }
            got
        });
        if raced {
            last.asked = 0;
            crate::descriptor::host::read_short(start);
            return (0, true);
        }
        last.partial = Some(crate::frame::current());
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
            (size, true)
        } else {
            crate::descriptor::host::read_all(start);
            (size, false)
        }
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    /// Returns `Some(cpu_id)` when all subresources succeeded into `CpuStaging`.
    fn detile(&self, tiled: &[u8]) -> Option<u64> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        self.dirty.store(true, Release);
        let held = self.judge_levels();
        // Detiled on the card and no staging buffer: what changed is noted
        // (dirty, the levels judged), and the next list that samples it uploads.
        let cpu = self.current_cpu()?;
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        struct MipsGuard<'a>(&'a std::sync::atomic::AtomicU32, u32, u32, u32);
        impl Drop for MipsGuard<'_> {
            fn drop(&mut self) {
                self.0
                    .store(update_written_mips(self.1, self.2, self.3), Release);
            }
        }
        let mut mips_guard = MipsGuard(&self.written_mips, self.written_mips.load(Acquire), 0, 0);
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (VIctory 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(self.bytes.saturating_sub(footprint.Offset) as usize);
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(cpu.data.add(footprint.Offset as usize), len)
            };
            if mip < 32 && held & (1 << mip) == 0 {
                // Only zero-fill unheld slices that previously held detiled bytes;
                // fresh and recycled staging slices already start zeroed.
                if should_zero_unheld_mip(mips_guard.1, mip) {
                    linear.fill(0);
                    mips_guard.3 |= 1 << mip;
                }
                continue;
            }
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return None;
            }
            if mip < 32 {
                mips_guard.2 |= 1 << mip;
            }
        }
        drop(mips_guard);
        cpu.populated.store(true, Release);
        Some(cpu.id)
    }

    /// Levels on demand: which levels are the title's is judged here, once, for
    /// what the staging buffer (or the card's detile) holds from now on.
    fn judge_levels(&self) -> u32 {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.on_demand {
            return u32::MAX;
        }
        let judged = self.judgement();
        self.judged[0].store(judged[0], Relaxed);
        self.judged[1].store(judged[1], Relaxed);
        let mut held = crate::tiles::cap_levels(
            self.held_levels(judged),
            u64::from(self.layout.desc.width),
            self.layout.desc.height,
            self.layout.mips.len(),
            self.layout.first_tail_mip as usize,
            crate::tiles::max_dim(),
        );
        held &= if self.first < 32 { !0u32 << self.first } else { 0 };
        self.detiled.store(held, Relaxed);
        held
    }

    pub(crate) fn has_cpu(&self) -> bool {
        self.cpu.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub(crate) fn current_cpu(&self) -> Option<Arc<CpuStaging>> {
        self.cpu.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn acquire_upload(
        self: &Arc<Self>,
        make: impl FnOnce() -> Option<CpuStaging>,
    ) -> Option<(UploadGuard, bool)> {
        {
            let guard = self.cpu.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.as_ref() {
                self.pending_uploads
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                return Some((
                    UploadGuard {
                        staging: self.clone(),
                        cpu: existing.clone(),
                    },
                    false,
                ));
            }
        }
        let made = make()?;
        let mut duplicate = None;
        let (cpu, newly_made) = {
            let mut guard = self.cpu.lock().unwrap_or_else(|e| e.into_inner());
            self.pending_uploads
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            if let Some(existing) = guard.as_ref() {
                duplicate = Some(made);
                (existing.clone(), false)
            } else {
                let cpu = Arc::new(made);
                *guard = Some(cpu.clone());
                self.written_mips
                    .store(0, std::sync::atomic::Ordering::Release);
                (cpu, true)
            }
        };
        drop(duplicate);
        Some((UploadGuard { staging: self.clone(), cpu }, newly_made))
    }

    pub(crate) fn acquire_upload_for_texture(
        self: &Arc<Self>,
        texture: &ID3D12Resource,
    ) -> Option<(UploadGuard, bool)> {
        self.acquire_upload(|| {
            let host = host()?;
            // SAFETY: live host texture.
            let d = unsafe { texture.GetDesc() };
            allocate_cpu_staging(host, self.bytes, self.resource, &d)
        })
    }

    /// Acquires and ensures a populated [`CpuStaging`] for a submission prelude
    /// upload, aborting without clearing `dirty` or claiming upload whenever
    /// `refresh()` leaves the buffer unpopulated.
    pub(crate) fn prepare_prelude_upload(
        self: &Arc<Self>,
        make: impl FnOnce() -> Option<CpuStaging>,
    ) -> Option<(UploadGuard, bool)> {
        use std::sync::atomic::Ordering::Acquire;
        if self.uploaded.load(Acquire) && !self.dirty.load(Acquire) {
            self.release_cpu_if_idle();
            return None;
        }
        let (guard, _newly_made) = self.acquire_upload(make)?;
        if !guard.cpu().is_populated() {
            self.refresh();
        }
        if !guard.cpu().is_populated() {
            drop(guard);
            return None;
        }
        let Some(first_upload) = claim_upload(&self.uploaded, &self.dirty) else {
            drop(guard);
            return None;
        };
        Some((guard, first_upload))
    }

    /// Acquires an [`UploadGuard`] for direct list-time recording, refreshing
    /// synchronously when re-acquiring for an already-uploaded texture so an
    /// unpopulated zeroed buffer is never committed to `CopyTextureRegion`.
    fn prepare_direct_upload(
        self: &Arc<Self>,
        make: impl FnOnce() -> Option<CpuStaging>,
    ) -> DirectUpload {
        let Some((guard, _newly_made)) = self.acquire_upload(make) else {
            return DirectUpload::OutOfMemory;
        };
        if self.uploaded.load(std::sync::atomic::Ordering::Acquire) && !guard.cpu().is_populated() {
            self.refresh();
            if !guard.cpu().is_populated() {
                drop(guard);
                return DirectUpload::Unpopulated;
            }
        }
        DirectUpload::Ready(guard)
    }

    fn prepare_direct_upload_for_texture(
        self: &Arc<Self>,
        texture: &ID3D12Resource,
    ) -> DirectUpload {
        self.prepare_direct_upload(|| {
            let host = host()?;
            // SAFETY: live host texture.
            let d = unsafe { texture.GetDesc() };
            allocate_cpu_staging(host, self.bytes, self.resource, &d)
        })
    }

    pub(crate) fn release_cpu_if_idle(&self) {
        use std::sync::atomic::Ordering::Acquire;
        if self.pending_uploads.load(Acquire) != 0
            || !self.uploaded.load(Acquire)
            || self.dirty.load(Acquire)
        {
            return;
        }
        let taken = {
            let mut guard = self.cpu.lock().unwrap_or_else(|e| e.into_inner());
            if self.pending_uploads.load(Acquire) != 0
                || !self.uploaded.load(Acquire)
                || self.dirty.load(Acquire)
            {
                None
            } else {
                guard.take()
            }
        };
        drop(taken);
    }

    /// The staging buffer of a texture detiled on the card, made now for an
    /// upload that goes the CPU's way (`crate::detile` had no room or no table).
    fn ensure_cpu(&self, make: impl FnOnce() -> Option<CpuStaging>) -> bool {
        if self.has_cpu() {
            return true;
        }
        let Some(made) = make() else {
            return false;
        };
        let mut duplicate = None;
        // Maintain `last -> cpu` lock order across `Staging`.
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut guard = self.cpu.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_some() {
                duplicate = Some(made);
            } else {
                self.dirty.store(true, std::sync::atomic::Ordering::Release);
                self.written_mips
                    .store(0, std::sync::atomic::Ordering::Release);
                let cpu = Arc::new(made);
                let cpu_id = cpu.id;
                *guard = Some(cpu);
                last.reset_for_new_cpu(cpu_id);
            }
        }
        drop(last);
        drop(duplicate);
        true
    }

    /// The subresources of the staging layout, for `crate::detile::reserve`.
    fn subs(&self) -> Vec<crate::detile::Sub> {
        self.footprints
            .iter()
            .zip(&self.rows)
            .enumerate()
            .map(|(i, (f, &rows))| {
                let (mip, slice) = self.part(i);
                crate::detile::Sub {
                    mip,
                    slice,
                    offset: f.Offset,
                    row_pitch: u64::from(f.Footprint.RowPitch),
                    rows,
                    depth: f.Footprint.Depth,
                }
            })
            .collect()
    }

    /// At submission, for an upload detiled on the card: title memory as it is
    /// now goes into the upload's slice and its detile into the submission's
    /// first list.
    pub(crate) fn gpu_fill(&self, upload: &Arc<crate::detile::Upload>) {
        use std::sync::atomic::Ordering::Relaxed;
        if upload.in_flight() {
            crate::detile::reuse(upload);
            return;
        }
        let started = std::time::Instant::now();
        let (start, size) = (self.memory as usize, self.read);
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let asked = crate::watch::writes_since(start, start + size, false, u64::MAX)
            .or_else(|| crate::watch::writes_since(start, start + size, true, u64::MAX));
        if let Some((now, _)) = asked {
            last.asked = now;
        }
        with_read(size, |read| {
            crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
            last.hash = Some(digest(read));
            let held = self.judge_levels();
            let expected = if crate::detile::check_due() {
                self.expected(read, held)
            } else {
                None
            };
            crate::detile::fill(
                upload,
                &read[..(upload.raw_len() as usize).min(size)],
                held,
                expected,
            );
        });
        drop(last);
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(size as u64, Relaxed);
    }

    /// What the card's detile of `read` must give (`VICTORY_GPU_DETILE_VERIFY`).
    fn expected(&self, read: &[u8], held: u32) -> Option<crate::detile::Expected> {
        let mut bytes = vec![0u8; self.bytes as usize];
        let mut ranges = Vec::new();
        let n = u64::from(self.layout.desc.element_bytes);
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let at = footprint.Offset as usize;
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(bytes.len().saturating_sub(at));
            if mip < 32 && held & (1 << mip) == 0 {
                ranges.push((at as u64, len as u64));
                continue;
            }
            self.layout
                .detile(read, mip, slice, bytes.get_mut(at..at + len)?, pitch, pitch * rows as usize)
                .ok()?;
            let m = self.layout.mips.get(mip as usize)?;
            for z in 0..u64::from(m.depth) {
                for y in 0..u64::from(m.height) {
                    ranges.push((
                        at as u64 + z * (pitch as u64 * u64::from(rows)) + y * pitch as u64,
                        u64::from(m.width) * n,
                    ));
                }
            }
        }
        Some(crate::detile::Expected {
            bytes,
            ranges,
            what: format!("{:?} at {:#x}", self.layout.desc, self.memory as usize),
        })
    }
}

#[cfg(test)]
#[path = "texture_detile_tests.rs"]
mod detile_fallback_tests;

enum ExactUnlocked {
    Read { changed: bool },
    Raced,
    Missing,
}

enum DirectUpload {
    Ready(UploadGuard),
    Unpopulated,
    OutOfMemory,
}

/// Which way a recorded upload goes.
enum Route {
    /// Detiled on the card, from these slices.
    Card(Arc<crate::detile::Upload>),
    /// The CPU's way: the staging buffer is there.
    Cpu,
    /// Neither could be had now.
    Nothing,
}

/// The way of an upload of `staging` about to be recorded: a staging state with
/// a staging buffer keeps it; one without asks `reserve` for the card's slices,
/// and on any refusal has `make` make its staging buffer at once. Never waits.
fn route(
    staging: &Staging,
    reserve: impl FnOnce() -> Result<Arc<crate::detile::Upload>, crate::detile::Why>,
    make: impl FnOnce() -> Option<CpuStaging>,
) -> Route {
    if staging.has_cpu() {
        return Route::Cpu;
    }
    match reserve() {
        Ok(upload) => Route::Card(upload),
        Err(why) => {
            crate::detile::refused(why);
            if staging.ensure_cpu(make) {
                Route::Cpu
            } else {
                Route::Nothing
            }
        }
    }
}

/// Records `staging`'s upload from `upload`'s slice of the card's detile ring
/// (`crate::detile`): the copies here, the fill and detile at submission.
fn upload_on_card(
    list: &HostList,
    resource: This,
    copy: &Arc<crate::resource::HostTexture>,
    staging: Arc<Staging>,
    upload: Arc<crate::detile::Upload>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(out) = crate::detile::out_buffer() else {
        return;
    };
    let texture = &copy.texture;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    const COPY_DEST: u32 = 0x400;
    aliasing_barrier(list, texture, &staging.uploaded);
    crate::list::ensure_state(list, resource, COPY_DEST);
    for (i, footprint) in staging.footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let mut placed = *footprint;
        placed.Offset += upload.out_offset();
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the ring lives for the run.
            pResource: unsafe { std::mem::transmute_copy(&out) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: placed },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    {
        let staging = staging.clone();
        let sent_copy = copy.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, std::sync::atomic::Ordering::Release);
            staging.dirty.store(false, Relaxed);
            sent_copy.note_sent();
        });
    }
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    list.defer_gpu_texture(staging.clone(), upload);
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    match on_demand {
        Some(on_demand) => {
            list.defer_host(move || {
                let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
                staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
                if waiting {
                    crate::descriptor::host::levels_waiting(staging.memory as u64);
                }
            });
        }
        None => {
            list.defer_host(move || noted.note_held());
        }
    }
}

fn allocate_cpu_staging(
    host: &crate::host::Host,
    total: u64,
    resource: usize,
    d: &D3D12_RESOURCE_DESC,
) -> Option<CpuStaging> {
    match crate::pool::staging(host, total) {
        Some((piece, buffer, base, data)) => Some(CpuStaging::new(buffer, base, Some(piece), data, total)),
        None => {
            let speculative = PICKING.get().is_some() && !BAKING.get();
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.upload_buffer(total)?;
            crate::host::name(&buffer, || {
                format!(
                    "staging of {resource:#x} {}x{}x{} f{}",
                    d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                )
            });
            Some(CpuStaging::new(buffer, 0, None, data, total))
        }
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut print = 0u128;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            print = print.rotate_left(37) ^ digest(&read[..bytes]).0;
        };
        if len <= 3 * WINDOW {
            take(0, len);
        } else {
            take(0, WINDOW);
            take((len / 2) & !0xfff, WINDOW);
            take(len - WINDOW, WINDOW);
        }
    });
    let first = (print as u64 ^ (print >> 64) as u64).to_le_bytes();
    u64::from_le_bytes(first) | 1
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `VICTORY_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some((from, held)) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return false;
    };
    let layout = &layout.planes[0].layout;
    if from > crate::resource::read_from(layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    with_read(size, |read| {
        if crate::host::read_there(memory, read) == 0 {
            return false;
        }
        digest(read) == held
    })
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((memory as u64, layout.bytes_from(crate::resource::read_from(layout, first))))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
/// Only of a texture at an address the title mapped
/// ([`crate::resource::at_title_address`]): the memory of any other is all
/// there while it lives. The pass over textures picked by index asked it of
/// every texture object it took, 20,000-57,000 every 5 seconds, most of them
/// read through tables (a question per 256 pages: 18-111 us for 1-16 MB,
/// milliseconds when the pages had left the working set, and each such page
/// read back into it), for 66 found not all there in a whole run
/// (coolfox-20261126-223059); the pass's unattributed time went with their
/// count, 13 us each. Of one at a title address, the runtime's views of
/// physical pages answer where they cover the memory ([`all_there`]: one
/// look, under a microsecond), as they do for placed textures
/// ([`mapped_bytes`]). `VICTORY_STAGED_ASK_ALL=1`: Windows is asked of every
/// texture, as before.
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    let whole = !ask
        || if *ALL.get_or_init(|| std::env::var_os("VICTORY_STAGED_ASK_ALL").is_some_and(|v| v == "1")) {
            committed(s.memory, s.read)
        } else {
            !crate::resource::at_title_address(resource) || all_there(s.memory, s.read)
        };
    Some((s.read as u64, whole))
}

/// Whether all of `[at, at + len)` is mapped: by the runtime's views of
/// physical pages where any lies there (as [`mapped_bytes`] asks), else by
/// asking Windows ([`committed`]).
fn all_there(at: *const u8, len: usize) -> bool {
    match by_views().then(|| crate::inplace::shown_bytes(at as usize, len)).flatten() {
        Some(there) => there >= len as u64,
        None => committed(at, len),
    }
}

/// Whether how much of title memory is mapped is asked of the runtime's
/// views of physical pages first (`VICTORY_MAPPED_BY_VIEWS=0`: of Windows).
fn by_views() -> bool {
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BY_VIEWS.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if crate::watch::soft().is_some() {
        // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`)
        // are committed as far as the title goes, and stay as they are;
        // Windows is asked about what lies between them.
        let runs = crate::watch::soft_runs(at as usize, len);
        if runs.is_empty() {
            return committed_there(at, len);
        }
        let (mut from, end) = (at as usize, at as usize + len);
        for (run, bytes) in runs {
            if run > from && !committed_there(from as *const u8, run - from) {
                return false;
            }
            from = run + bytes;
        }
        return from >= end || committed_there(from as *const u8, end - from);
    }
    // Memory the runtime mapped lazily is committed as far as the title
    // goes: made real before Windows is asked.
    crate::watch::materialize(at as usize, len);
    committed_there(at, len)
}

/// [`committed`], of memory the host has mapped or has not.
fn committed_there(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `VICTORY_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    if by_views()
        && let Some(there) = crate::inplace::shown_bytes(start, len)
    {
        return there;
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
fn staging_layout(
    resource: This,
) -> Option<(
    *const u8,
    crate::resource::ResourceDesc,
    victory_formats::texture::Layout,
)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    Some((memory, desc, layout))
}

fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    let texture = &copy.texture;
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let (pre_loaded, first) = if on_demand {
        let (memory, desc, layout) = staging_layout(resource)?;
        let judged = judgement_at(memory, layout.size);
        let first = on_demand_first(&layout, memory, first, judged, crate::tiles::max_dim());
        (Some((memory, desc, layout)), first)
    } else {
        (None, first)
    };
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first.max(copy.base)
        && s.serial == copy.serial
    {
        return Some(s.clone());
    }
    let (memory, desc, layout) = match pre_loaded {
        Some(loaded) => loaded,
        None => staging_layout(resource)?,
    };
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let skip_cpu = is_movie_plane_layout(on_demand, &layout.desc, &footprints)
        || (crate::detile::on() && crate::detile::ready());
    let made = if !skip_cpu {
        Some(allocate_cpu_staging(host, total, resource as usize, &d)?)
    } else {
        None
    };
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    let s = Arc::new(Staging {
        cpu: Mutex::new(made.map(Arc::new)),
        pending_uploads: std::sync::atomic::AtomicU32::new(0),
        resource: resource as usize,
        #[cfg(feature = "diagnostics")]
        size: total,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: total,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
        written_mips: std::sync::atomic::AtomicU32::new(0),
    });
    map.insert(resource as usize, s.clone());
    live_add(resource as usize, memory as usize);
    Some(s)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Whether memory is all there is answered by the runtime's views of
    /// physical pages where they lie, and by Windows where none does.
    #[test]
    fn all_there_asks_the_views_where_they_lie() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const BLOCK: usize = 64 << 10;
        // SAFETY: a reservation of our own, its first two blocks committed.
        let at = unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE, PAGE_READWRITE);
            VirtualAlloc(at, 2 * BLOCK, MEM_COMMIT, PAGE_READWRITE);
            at as usize
        };
        let there = |len| super::all_there(at as *const u8, len);
        assert!(there(2 * BLOCK));
        assert!(!there(3 * BLOCK));
        // The runtime's views of the first two blocks answer for them.
        for block in 0..2 {
            crate::title_memory_view(at + block * BLOCK, BLOCK, 9, 0);
        }
        assert!(there(2 * BLOCK));
        assert!(!there(3 * BLOCK));
        crate::inplace::views_gone(at, 4 * BLOCK);
        // SAFETY: our reservation, released whole.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

/// [`claim_upload`] (ported from Belobug/VIctory-Belobug-AMD 5d6bd84).
#[cfg(test)]
mod prelude_upload_tests {
    use super::claim_upload;
    use std::sync::atomic::{AtomicBool, Ordering::Release};

    /// The first upload is claimed, a second list of the submission skips,
    /// an unchanged texture skips, a changed one is claimed in the same
    /// submission, every time it changes.
    #[test]
    fn first_upload_clean_skip_and_immediate_same_frame_reupload() {
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
    }

    /// A ring of three buffers written in turn (a video's) never shows a
    /// picture older than the one its buffer holds, a held picture
    /// included.
    #[test]
    fn three_buffer_ring_never_displays_stale_frame() {
        let ring: [(AtomicBool, AtomicBool); 3] = std::array::from_fn(|_| (AtomicBool::new(false), AtomicBool::new(true)));
        let mut shown = [0u32; 3];
        let schedule = [
            (0, 1, true),
            (1, 2, true),
            (2, 3, true),
            (0, 4, true),
            (1, 5, true),
            (1, 5, false),
            (2, 6, true),
            (0, 7, true),
            (1, 8, true),
            (2, 9, true),
            (0, 10, true),
            (1, 11, true),
        ];
        for (slot, picture, changed) in schedule {
            let (uploaded, dirty) = &ring[slot];
            if changed {
                dirty.store(true, Release);
            }
            if claim_upload(uploaded, dirty).is_some() {
                shown[slot] = picture;
            }
            assert_eq!(shown[slot], picture, "slot {slot} shows picture {} instead of {picture}", shown[slot]);
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p victory-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// What the pass over textures picked by index pays per slot outside its
    /// timed parts (2026-11-26): asking whether a staged texture's memory is
    /// all there (`staged(_, true)`, a question per 256 pages), and the
    /// fingerprint of 48 KiB made after each upload and each texture found
    /// the same. For `cargo test -p victory-gpu --release --lib pass_costs --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn pass_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        use windows_sys::Win32::System::ProcessStatus::K32EmptyWorkingSet;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        for mb in [1usize, 4, 16] {
            let len = mb << 20;
            // SAFETY: memory of our own, committed and touched.
            let at = unsafe {
                let at = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                std::ptr::write_bytes(at.cast::<u8>(), 1, len);
                at as usize
            };
            const N: u32 = 200;
            let began = std::time::Instant::now();
            for _ in 0..N {
                assert!(super::committed(at as *const u8, len));
            }
            println!("{mb} MB, all in the working set: whether it is all there, {:.1} us", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            // Pages out of the working set (trimmed, as Windows does to a
            // process under pressure) are asked again by a read of a byte.
            let mut worst = 0f64;
            for _ in 0..5 {
                // SAFETY: our own process.
                unsafe { K32EmptyWorkingSet(GetCurrentProcess()) };
                let began = std::time::Instant::now();
                assert!(super::committed(at as *const u8, len));
                worst = worst.max(began.elapsed().as_secs_f64() * 1e6);
            }
            println!("{mb} MB, just trimmed from the working set: {worst:.1} us");
            let began = std::time::Instant::now();
            for _ in 0..N {
                std::hint::black_box(super::fingerprint(at as u64, len as u64));
            }
            println!("{mb} MB: a fingerprint, {:.1} us", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them.
    #[test]
    fn a_digest_tells_bytes_apart() {
        use super::digest;
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| (i * 37 >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `VICTORY_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("VICTORY_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}

#[cfg(test)]
mod plane_same_tests {
    #[test]
    fn plane_step_skips_static_and_trusts_active_video() {
        let mut last = super::Last::default();
        let d = |seed: u8| super::digest(&[seed; 16]);
        let samples = std::cell::Cell::new(0usize);
        let unchanged = |last: &mut super::Last, frame: u64, val: u8| {
            last.plane_is_unchanged(frame, || {
                samples.set(samples.get() + 1);
                d(val)
            })
        };
        let commit = |last: &mut super::Last, frame: u64, val: Option<u8>| {
            let snap = (val.is_some() && last.wants_plane_digest(frame)).then(|| {
                samples.set(samples.get() + 1);
                d(val.unwrap())
            });
            last.commit_plane_uploaded(frame, snap);
        };

        // First upload commits baseline directly; no redundant second upload needed.
        commit(&mut last, 1, Some(10));
        assert_eq!(samples.get(), 1);
        assert!(unchanged(&mut last, 2, 10));
        assert!(unchanged(&mut last, 2, 10));
        assert_eq!(samples.get(), 3);

        // Mid-frame write misses the skip; if its upload is never committed
        // (e.g., plane_upload returns None or the list is discarded), `last.plane`
        // must not advance to the new digest.
        assert!(!unchanged(&mut last, 2, 99));
        assert_eq!(samples.get(), 4);
        assert!(!unchanged(&mut last, 2, 99));
        assert_eq!(samples.get(), 4);
        assert!(!unchanged(&mut last, 3, 99));
        assert_eq!(samples.get(), 5);

        // Committing the change records change 1; subsequent static frames skip again.
        commit(&mut last, 3, Some(99));
        assert_eq!(samples.get(), 6);
        assert!(unchanged(&mut last, 4, 99));
        assert_eq!(samples.get(), 7);

        // Four consecutive changing commits reach VIDEO (4) and enter the 30-frame trust window.
        commit(&mut last, 5, Some(11)); // change 1 (after static frame 4 reset)
        commit(&mut last, 6, Some(12)); // change 2
        commit(&mut last, 7, Some(13)); // change 3
        commit(&mut last, 8, Some(14)); // change 4 -> trust_until = 38, clears pre-window digest
        assert_eq!(samples.get(), 11);

        // Inside the trust window [9..37], returns false without hashing.
        assert!(!last.wants_plane_digest(9));
        assert!(!unchanged(&mut last, 9, 14));
        assert!(!unchanged(&mut last, 37, 14));
        // Different video frame uploaded during the trust window leaves no stale digest behind.
        commit(&mut last, 20, Some(99));
        assert_eq!(samples.get(), 11);

        // At frame 38, trust expires; returning to pre-window value 14 must NOT falsely skip.
        assert!(last.wants_plane_digest(38));
        assert!(!unchanged(&mut last, 38, 14));
        assert_eq!(samples.get(), 12);
        // Committing value 14 at frame 38 re-establishes the baseline so frame 39 skips.
        commit(&mut last, 38, Some(14));
        assert!(unchanged(&mut last, 39, 14));
        assert_eq!(samples.get(), 14);
    }
}

#[cfg(test)]
mod on_demand_staging_tests {
    use super::{on_demand_first, should_zero_unheld_mip, update_written_mips};
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    struct Reserved {
        ptr: *mut u8,
    }

    impl Reserved {
        fn new(size: usize) -> Self {
            // SAFETY: reserving an anonymous region for test commit boundaries.
            let ptr = unsafe {
                VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE).cast::<u8>()
            };
            assert!(!ptr.is_null(), "VirtualAlloc(MEM_RESERVE) failed");
            Self { ptr }
        }

        fn commit(&self, offset: u64, len: u64) {
            // SAFETY: offset..offset+len lies inside the reserved region.
            let p = unsafe {
                VirtualAlloc(
                    self.ptr.add(offset as usize).cast(),
                    len as usize,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            assert!(!p.is_null(), "VirtualAlloc(MEM_COMMIT) failed at {offset}+{len}");
        }
    }

    impl Drop for Reserved {
        fn drop(&mut self) {
            // SAFETY: owned MEM_RESERVE region.
            unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn on_demand_first_tracks_committed_levels_and_max_dim() {
        let desc = Desc {
            dimension: Dimension::Tex2d,
            width: 2048,
            height: 2048,
            depth: 1,
            mips: 12,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        };
        let layout = Layout::new(&desc).expect("2048x2048 BC7 layout");
        let last = (layout.mips.len() - 1) as u32;
        let region = Reserved::new(layout.size as usize);

        // Uncommitted region (`held == 0`): allocate only the smallest mip.
        assert_eq!(
            on_demand_first(&layout, region.ptr, 0, [0, u64::MAX], None),
            last
        );

        // Committing the tail block raises the staging coverage to the tail.
        let tail_bytes = layout.alignment.min(layout.slice_size);
        region.commit(0, tail_bytes);
        assert_eq!(
            on_demand_first(&layout, region.ptr, 0, [0, u64::MAX], None),
            layout.first_tail_mip
        );
        assert_eq!(
            on_demand_first(
                &layout,
                region.ptr,
                layout.first_tail_mip + 1,
                [0, u64::MAX],
                None
            ),
            layout.first_tail_mip + 1
        );

        // Committing upper mip 2 (512x512) lowers `first` to 2 without committing mips 0..2.
        let m2_start = layout.mips[2].offset;
        let m2_end = layout.mips[1].offset;
        region.commit(m2_start, m2_end - m2_start);
        assert_eq!(
            on_demand_first(&layout, region.ptr, 0, [0, u64::MAX], None),
            2
        );

        // Even with mips 0..2 fully committed, `max_dim = Some(512)` caps staging to mip 2.
        region.commit(0, layout.size);
        assert_eq!(
            on_demand_first(&layout, region.ptr, 0, [0, u64::MAX], None),
            0
        );
        assert_eq!(
            on_demand_first(&layout, region.ptr, 0, [0, u64::MAX], Some(512)),
            2
        );
        assert_eq!(
            on_demand_first(&layout, region.ptr, 3, [0, u64::MAX], Some(512)),
            3
        );
    }

    #[test]
    fn written_mips_tracks_zeroing_across_multiple_slices() {
        let mut mask = 0u32;
        assert!(!should_zero_unheld_mip(mask, 2));
        // First refresh detiles mip 2 across all slices.
        mask = update_written_mips(mask, 1 << 2, 0);
        assert_eq!(mask, 1 << 2);
        // When mip 2 later becomes unheld on a 6-slice cubemap, every slice sees `true`
        // during the pass before the post-pass update clears bit 2.
        let mut zeroed_now = 0u32;
        for _slice in 0..6 {
            assert!(should_zero_unheld_mip(mask, 2));
            zeroed_now |= 1 << 2;
        }
        mask = update_written_mips(mask, 0, zeroed_now);
        assert_eq!(mask, 0);
        // Subsequent refreshes skip redundant zero-fills while mip 2 remains unheld.
        assert!(!should_zero_unheld_mip(mask, 2));
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_hash_every, should_copy_subresource};

    #[test]
    fn hash_every_defaults_to_8_and_rejects_zero_or_invalid() {
        assert_eq!(parse_hash_every(None), 8);
        assert_eq!(parse_hash_every(Some("0")), 8);
        assert_eq!(parse_hash_every(Some("-4")), 8);
        assert_eq!(parse_hash_every(Some("abc")), 8);
        assert_eq!(parse_hash_every(Some(" 32 ")), 32);
        assert_eq!(parse_hash_every(Some("1")), 1);
    }

    #[test]
    fn should_copy_subresource_skips_unheld_or_unbacked_mips() {
        assert!(should_copy_subresource(None, None, 0));
        assert!(should_copy_subresource(Some(0b0101), Some(0b0111), 2));
        assert!(!should_copy_subresource(Some(0b0101), Some(0b0001), 2));
        assert!(!should_copy_subresource(Some(0b0001), Some(0b0101), 2));
        assert!(should_copy_subresource(Some(0), Some(0), 32));
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;

    /// The next texture in use strictly above `address` and below `limit`
    /// bounds a stream window; one starting at `address` itself (shared memory)
    /// or at/above `limit` does not end it.
    #[test]
    fn the_next_texture_above_an_address_ends_its_stream() {
        let set: std::collections::BTreeSet<(usize, usize)> =
            [(0x1000, 1), (0x5000, 2), (0x5000, 3), (0x9000, 4)].into();
        assert_eq!(next_after(&set, 0x2000, 0x10000), Some(0x5000));
        assert_eq!(next_after(&set, 0x1000, 0x10000), Some(0x5000));
        assert_eq!(next_after(&set, 0x5000, 0x10000), Some(0x9000));
        assert_eq!(next_after(&set, 0x5000, 0x9000), None, "not at the limit");
        assert_eq!(next_after(&set, 0x9000, usize::MAX), None);
        assert_eq!(next_after(&set, usize::MAX, usize::MAX), None);
        assert_eq!(next_after(&set, 0xA000, 0x9000), None);
    }

    #[test]
    fn live_set_handles_reinsertion_and_forget() {
        let mut set = std::collections::BTreeSet::new();
        let mut starts = None;
        live_add_to(&mut set, &mut starts, 10, 0x4000);
        live_add_to(&mut set, &mut starts, 11, 0x8000);
        assert_eq!(next_after(&set, 0x1000, 0x10000), Some(0x4000));

        // Reusing resource id at a new address moves it in `set`.
        live_add_to(&mut set, &mut starts, 10, 0xC000);
        assert_eq!(next_after(&set, 0x1000, 0x10000), Some(0x8000));
        assert_eq!(next_after(&set, 0x9000, 0x10000), Some(0xC000));

        live_remove_from(&mut set, &mut starts, 10);
        assert_eq!(next_after(&set, 0x9000, 0x10000), None);
        live_remove_from(&mut set, &mut starts, 11);
        assert!(set.is_empty());
    }

    #[test]
    fn forget_serializes_live_remove_with_staging_lock() {
        let resource = 0xDEAD_0404usize;
        let addr = 0x7200_4000usize;

        // Hold `STAGING` to simulate `staging()` in progress; spawn `forget(resource)`
        // which must wait on `STAGING` before removing from `LIVE`.
        let staging_guard = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        let handle = std::thread::spawn(move || {
            forget(resource);
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        // `staging()` publishes to `LIVE` while still holding `STAGING`.
        live_add(resource, addr);
        drop(staging_guard);

        handle.join().expect("forget thread");
        assert_eq!(
            next_texture_after(addr - 0x1000, addr + 0x1000),
            None,
            "forget must not leave a stale entry in LIVE when racing with staging()"
        );
    }
}
