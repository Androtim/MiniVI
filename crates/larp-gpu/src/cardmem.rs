//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under:
    /// - `< 6200 MiB` budget (6 GB cards): budget less `1/32` (at least `160 MiB`,
    ///   `larpcity/larp#5690`) so tight 6 GB GPUs keep usable target room.
    /// - `>= 6200 MiB` budget (8 GB+ cards, whose Windows DXGI budget is ~6600-7000 MiB):
    ///   budget less `1/16` (at least `256 MiB`) so 8-12 GB GPUs preserve anti-spill
    ///   headroom before touching shared RAM.
    pub(crate) fn target(&self) -> u64 {
        if self.budget < SMALL_BUDGET_THRESHOLD {
            self.budget.saturating_sub((self.budget / 32).max(MARGIN_LEAST_SMALL))
        } else {
            self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
        }
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// Budgets below 6200 MiB (~6.05 GiB, aligned with `pager.rs`) use the tighter
/// 6 GB target margin (`larpcity/larp#5690`) while real 8 GB Windows DXGI
/// budgets (~6600-7000 MiB) keep the `1/16` anti-spill headroom.
const SMALL_BUDGET_THRESHOLD: u64 = 6200 << 20;
/// The least margin between the budget and the target on `< 6200 MiB` cards.
const MARGIN_LEAST_SMALL: u64 = 160 << 20;
/// The least margin between the budget and the target on `>= 6200 MiB` cards.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    spares: usize,
    governor: DynamicGovernor,
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
    spares: SPARES_TIGHT,
    governor: DynamicGovernor::new(),
});

/// The card's room under the target at the last look, in bytes: the
/// target less the use, 0 past it; `u64::MAX` before a look or where the
/// system reports no figures ([`room`]).
static ROOM: AtomicU64 = AtomicU64::new(u64::MAX);

/// The card's room under the target as of the last look ([`ROOM`]),
/// without a look: for a caller under a lock of the title's, which a look
/// (this module's lock, the system's figures, the heaps' count) must not
/// be taken under (`crate::pager`'s loan).
pub(crate) fn room() -> u64 {
    ROOM.load(Relaxed)
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none.
fn look() -> (Option<Figures>, u64) {
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    l.figures = crate::host::host().and_then(|h| h.video_memory()).map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    ROOM.store(l.figures.map_or(u64::MAX, |f| f.target().saturating_sub(f.used)), Relaxed);
    PLACED_SINCE.store(0, Relaxed);
    let now = Instant::now();
    (l.frame, l.at) = (frame, Some(now));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    let figures = l.figures;
    let heaps = l.heaps;
    let next_spares = spare_blocks_with_hysteresis(figures, l.spares);
    l.spares = next_spares;
    let gov_change = if dynamic_vram_enabled() {
        l.governor.step(figures, now)
    } else {
        None
    };
    drop(l);
    if let Some((old_stage, new_stage, reason)) = gov_change {
        let (max_dim, tex_drop) = stage_policy(new_stage);
        DYNAMIC_STAGE.store(new_stage, Relaxed);
        AUTO_MAX_TEX_DIM.store(max_dim, Relaxed);
        AUTO_TEXTURE_DROP.store(u64::from(tex_drop), Relaxed);
        tracing::info!(
            old_stage,
            new_stage,
            max_tex_dim = max_dim,
            auto_texture_drop = tex_drop,
            used_mb = figures.map_or(0, |f| f.used >> 20),
            target_mb = figures.map_or(0, |f| f.target() >> 20),
            budget_mb = figures.map_or(0, |f| f.budget >> 20),
            "card memory: dynamic VRAM stage {old_stage} -> {new_stage} (max_tex_dim={max_dim}, drop=-{tex_drop}; {reason})"
        );
    }
    crate::texheap::keep_spares(next_spares);
    (figures, heaps)
}

/// Maximum empty heaps kept per streamed-texture pool (`<= 12` blocks:
/// `<= 768 MiB` at `64 MiB` blocks, `<= 384 MiB` at `32 MiB` blocks), scaled
/// down dynamically as target headroom shrinks.
pub(crate) const SPARES_ROOM: usize = 12;
/// Minimum empty heaps kept per pool when use exceeds target, headroom is
/// tight, or the system reports no figures.
pub(crate) const SPARES_TIGHT: usize = 2;
/// Hysteresis band required before lowering an already-raised spare count.
const SPARE_HYSTERESIS_BYTES: u64 = 256 << 20;

/// Computes the unbuffered target spare count for `figures` and heap `block`
/// size by scaling linearly with half of available target headroom.
/// On `< 9 GiB` budgets with hardware ray tracing active, caps spares at
/// [`SPARES_TIGHT`] so idle empty texture heaps do not consume RT VRAM headroom.
pub(crate) fn spare_blocks_for_block(figures: Option<Figures>, block: u64) -> usize {
    spare_blocks_for_block_with_rt(figures, block, crate::bvh::hooked())
}

pub(crate) fn spare_blocks_for_block_with_rt(figures: Option<Figures>, block: u64, hw_rt: bool) -> usize {
    let block = block.max(1);
    match figures {
        Some(f) if f.used <= f.target() => {
            if hw_rt && f.budget > 0 && f.budget < PLACE_TIGHT_UNDER {
                return SPARES_TIGHT;
            }
            let headroom = f.target().saturating_sub(f.used);
            ((headroom / 2 / block) as usize).clamp(SPARES_TIGHT, SPARES_ROOM)
        }
        Some(f) if f.used > f.target() && f.budget > 0 && f.budget < PLACE_TIGHT_UNDER => 1,
        _ => SPARES_TIGHT,
    }
}

/// Computes the unbuffered target spare count for `figures` using the active
/// texture heap block size.
#[cfg(test)]
pub(crate) fn spare_blocks(figures: Option<Figures>) -> usize {
    spare_blocks_for_block(figures, crate::texheap::block_size())
}

/// Updates the spare block target for `block` with a `256 MiB` hysteresis band
/// before lowering from `current`, while raising immediately when headroom grows.
pub(crate) fn spare_blocks_with_hysteresis_for_block(
    figures: Option<Figures>,
    current: usize,
    block: u64,
) -> usize {
    let block = block.max(1);
    let raw = spare_blocks_for_block(figures, block);
    if raw >= current {
        return raw;
    }
    let Some(f) = figures else {
        return SPARES_TIGHT;
    };
    if f.used > f.target() {
        return if f.budget > 0 && f.budget < PLACE_TIGHT_UNDER { 1 } else { SPARES_TIGHT };
    }
    let headroom = f.target().saturating_sub(f.used);
    let padded = (((headroom + SPARE_HYSTERESIS_BYTES) / 2 / block) as usize)
        .clamp(SPARES_TIGHT, SPARES_ROOM);
    if padded < current { padded } else { current }
}

/// Updates the spare block target with a `256 MiB` hysteresis band before
/// lowering from `current`, while raising immediately when headroom grows.
pub(crate) fn spare_blocks_with_hysteresis(figures: Option<Figures>, current: usize) -> usize {
    spare_blocks_with_hysteresis_for_block(figures, current, crate::texheap::block_size())
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static USER_TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);
/// Dynamic texture-detail drop managed by [`DynamicGovernor`] (`0..=2`).
static AUTO_TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);
/// Dynamic mip dimension cap managed by [`DynamicGovernor`] (`0`, `2048`, `1024`, `512`).
static AUTO_MAX_TEX_DIM: AtomicU32 = AtomicU32::new(0);
/// Active 4-stage governor level (`0..=4`).
static DYNAMIC_STAGE: AtomicU32 = AtomicU32::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: AtomicBool = AtomicBool::new(false);

static DYNAMIC_VRAM_ON: OnceLock<bool> = OnceLock::new();

const MAX_DYNAMIC_STAGE: u32 = 4;
/// Maximum governor stage reachable from soft over-target pressure while still
/// under the real DXGI budget (`Stage 1`: `2048px` cap, `0` mip drop). Stages
/// `2..=4` (`1024px` / mip drops) are reserved strictly for genuine over-budget
/// VRAM spills (`f.used > f.budget`).
const SOFT_MAX_DYNAMIC_STAGE: u32 = 1;
const HARD_OVER_BUDGET_HOLD: Duration = Duration::from_secs(2);
const HARD_OVER_BUDGET_COOLDOWN: Duration = Duration::from_secs(4);
const SOFT_OVER_TARGET_HOLD: Duration = Duration::from_secs(5);
const SOFT_OVER_TARGET_COOLDOWN: Duration = Duration::from_secs(6);
const RECOVERY_HOLD: Duration = Duration::from_secs(15);
const RECOVERY_COOLDOWN: Duration = Duration::from_secs(10);
const RECOVERY_MARGIN_MIN: u64 = 512 << 20;
const RECOVERY_MARGIN_MAX: u64 = 1024 << 20;

/// Maps governor `stage` (`0..=4`) to `(auto_max_tex_dim, auto_texture_drop)`:
/// - `0` (Healthy): `(0, 0)`
/// - `1` (Mild pressure): `(2048, 0)`
/// - `2` (Moderate pressure): `(1024, 0)`
/// - `3` (Heavy pressure): `(1024, 1)`
/// - `4` (Emergency): `(512, 2)`
pub(crate) const fn stage_policy(stage: u32) -> (u32, u32) {
    match stage {
        0 => (0, 0),
        1 => (2048, 0),
        2 => (1024, 0),
        3 => (1024, 1),
        _ => (512, 2),
    }
}

/// 4-stage graduated hysteresis state machine driving [`AUTO_MAX_TEX_DIM`] and
/// [`AUTO_TEXTURE_DROP`] from live DXGI VRAM pressure without stepping the
/// title's stream pool budget mid-world.
#[derive(Debug, Clone, Copy)]
struct DynamicGovernor {
    stage: u32,
    over_budget_since: Option<Instant>,
    over_target_since: Option<Instant>,
    under_recovery_since: Option<Instant>,
    last_change: Option<Instant>,
}

impl DynamicGovernor {
    const fn new() -> Self {
        Self {
            stage: 0,
            over_budget_since: None,
            over_target_since: None,
            under_recovery_since: None,
            last_change: None,
        }
    }

    fn reset_sustained(&mut self) {
        self.over_budget_since = None;
        self.over_target_since = None;
        self.under_recovery_since = None;
    }

    fn cooldown_elapsed(&self, now: Instant, cooldown: Duration) -> bool {
        self.last_change
            .is_none_or(|last| now.saturating_duration_since(last) >= cooldown)
    }

    fn step(
        &mut self,
        figures: Option<Figures>,
        now: Instant,
    ) -> Option<(u32, u32, &'static str)> {
        let Some(f) = figures.filter(|f| f.budget > 0) else {
            self.reset_sustained();
            return None;
        };

        let target = f.target();
        if f.used > f.budget {
            self.under_recovery_since = None;
            self.over_target_since.get_or_insert(now);
            let since = *self.over_budget_since.get_or_insert(now);
            if self.stage < MAX_DYNAMIC_STAGE
                && now.saturating_duration_since(since) >= HARD_OVER_BUDGET_HOLD
                && self.cooldown_elapsed(now, HARD_OVER_BUDGET_COOLDOWN)
            {
                let old = self.stage;
                self.stage += 1;
                self.reset_sustained();
                self.last_change = Some(now);
                return Some((old, self.stage, "over DXGI budget"));
            }
            return None;
        }

        if f.used > target {
            self.over_budget_since = None;
            self.under_recovery_since = None;
            if self.stage >= SOFT_MAX_DYNAMIC_STAGE {
                self.over_target_since = None;
                return None;
            }
            let since = *self.over_target_since.get_or_insert(now);
            if now.saturating_duration_since(since) >= SOFT_OVER_TARGET_HOLD
                && self.cooldown_elapsed(now, SOFT_OVER_TARGET_COOLDOWN)
            {
                let old = self.stage;
                self.stage += 1;
                self.reset_sustained();
                self.last_change = Some(now);
                return Some((old, self.stage, "sustained over VRAM target"));
            }
            return None;
        }

        self.over_budget_since = None;
        self.over_target_since = None;
        let recovery_margin = (f.budget / 6).clamp(RECOVERY_MARGIN_MIN, RECOVERY_MARGIN_MAX);
        if f.used.saturating_add(recovery_margin) <= f.budget {
            if self.stage > 0 {
                let since = *self.under_recovery_since.get_or_insert(now);
                if now.saturating_duration_since(since) >= RECOVERY_HOLD
                    && self.cooldown_elapsed(now, RECOVERY_COOLDOWN)
                {
                    let old = self.stage;
                    self.stage -= 1;
                    self.under_recovery_since = None;
                    self.last_change = Some(now);
                    return Some((old, self.stage, "VRAM headroom recovered"));
                }
            } else {
                self.under_recovery_since = None;
            }
        } else {
            // Neutral band (`<= target`, headroom < recovery_margin): hold steady.
            self.under_recovery_since = None;
        }
        None
    }
}

/// Whether the dynamic DXGI VRAM pressure governor (`LARP_DYNAMIC_VRAM`) is enabled.
/// Enabled by default when unset; `0` / `false` / `off` / `no` disables it.
pub fn dynamic_vram_enabled() -> bool {
    *DYNAMIC_VRAM_ON.get_or_init(|| crate::switch_on("LARP_DYNAMIC_VRAM"))
}

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if USER_TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

fn combine_texture_drop(user: u64, auto: u64) -> u32 {
    user.max(auto).min(u64::from(MOST_TEXTURE_DROP)) as u32
}

/// The levels below the title's choice; read at every band the title
/// chooses (`max(user, auto)` clamped to `0..=2`).
pub fn texture_drop() -> u32 {
    combine_texture_drop(
        USER_TEXTURE_DROP.load(Relaxed),
        AUTO_TEXTURE_DROP.load(Relaxed),
    )
}

/// The levels below the title's choice for a texture the title put in
/// `band` (0 the coarsest, 3 the finest and nearest): the player's texture
/// detail (and dynamic VRAM governor), or the per-frame streaming pressure's
/// distance-based thinning where that asks for more ([`Pressure`]).
pub fn band_drop(band: u32) -> u32 {
    BAND_CALLS.fetch_add(1, Relaxed);
    texture_drop().max(adaptive_drop(PRESSURE_LEVEL.load(Relaxed) as u32, band))
}

/// Bands chosen since the start, for the pressure's periodic line.
static BAND_CALLS: AtomicU64 = AtomicU64::new(0);

/// The levels the streaming pressure `level` takes off a texture in `band`:
/// the farthest bands first, the nearest last, so what is in front of the
/// camera keeps its detail longest.
pub(crate) fn adaptive_drop(level: u32, band: u32) -> u32 {
    let far = band <= 1;
    match level {
        0 => 0,
        1 => u32::from(far),
        2 => u32::from(band <= 2),
        3 => 1 + u32::from(far),
        _ => MOST_TEXTURE_DROP,
    }
}

/// Per-frame streaming pressure controller (`larpcity/larp#5690`): thins far
/// textures first while the stream pool refuses allocations or the card is
/// past its target, so near geometry/roads/faces keep detail on 6 GB cards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pressure {
    pub(crate) level: u32,
    hot: u32,
    calm: u32,
    bounces: u32,
    since_lower: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    pub(crate) refused: u64,
    pub(crate) pool_milli: u64,
    pub(crate) card_over: bool,
}

pub(crate) const MOST_PRESSURE: u32 = 4;
const CARD_OVER_MOST: u32 = 2;
const RAISE_FRAMES: u32 = 8;
const LOWER_FRAMES: u32 = 450;
const BOUNCE_FRAMES: u32 = 300;
const MOST_BOUNCES: u32 = 3;

impl Default for Pressure {
    fn default() -> Self {
        Self::NEW
    }
}

impl Pressure {
    const NEW: Pressure = Pressure { level: 0, hot: 0, calm: 0, bounces: 0, since_lower: u32::MAX };

    pub(crate) fn step(&mut self, s: Sample) -> Option<u32> {
        self.since_lower = self.since_lower.saturating_add(1);
        let card_pressed = s.card_over && self.level < CARD_OVER_MOST;
        let pressed = s.refused > 0 || card_pressed;
        if pressed {
            self.calm = 0;
            self.hot = self.hot.saturating_add(1);
            if self.hot >= RAISE_FRAMES && self.level < MOST_PRESSURE {
                self.hot = 0;
                if self.since_lower <= BOUNCE_FRAMES {
                    self.bounces = (self.bounces + 1).min(MOST_BOUNCES);
                }
                self.level += 1;
                return Some(self.level);
            }
            return None;
        }
        self.hot = 0;
        if s.pool_milli >= 900 || (s.card_over && self.level <= CARD_OVER_MOST) {
            self.calm = 0;
            return None;
        }
        self.calm = self.calm.saturating_add(1);
        if self.level > 0 && self.calm >= LOWER_FRAMES << self.bounces {
            self.calm = 0;
            self.level -= 1;
            self.since_lower = 0;
            if self.level == 0 {
                self.bounces = self.bounces.saturating_sub(1);
            }
            return Some(self.level);
        }
        None
    }
}

static PRESSURE_LEVEL: AtomicU64 = AtomicU64::new(0);
static PRESSURE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PRESSURE: Mutex<(Pressure, u64)> = Mutex::new((Pressure::NEW, 0));

/// Steps the streaming pressure once per title frame (`crate::frame`).
pub(crate) fn pressure_tick(frame: u64) {
    let last = PRESSURE_FRAME.load(Relaxed);
    if last == frame || PRESSURE_FRAME.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let Some((refused_total, used, budget)) = crate::pager::pressure_sample() else { return };
    let Ok(mut g) = PRESSURE.try_lock() else { return };
    let (p, seen) = &mut *g;
    let refused = refused_total.saturating_sub(*seen);
    *seen = refused_total;
    let card_over = figures().is_some_and(|f| f.used > f.target());
    let pool_milli = if budget == 0 { 0 } else { (u128::from(used) * 1000 / u128::from(budget)) as u64 };
    if frame.is_multiple_of(600) {
        tracing::debug!(
            level = p.level,
            pool_mb = used >> 20,
            budget_mb = budget >> 20,
            refused,
            card_over,
            bands = BAND_CALLS.load(Relaxed),
            "streaming pressure"
        );
    }
    if let Some(level) = p.step(Sample { refused, pool_milli, card_over }) {
        PRESSURE_LEVEL.store(u64::from(level), Relaxed);
        tracing::info!(
            level,
            pool_mb = used >> 20,
            budget_mb = budget >> 20,
            refused,
            card_over,
            "streaming pressure: far streamed textures thinned to level {level} of {MOST_PRESSURE} (0: as the title \
             chooses); the nearest keep their detail longest"
        );
    }
}

/// Current streaming pressure level (`0..=4`).
pub fn pressure_level() -> u32 {
    PRESSURE_LEVEL.load(Relaxed) as u32
}

/// Dynamic texture-detail drop currently requested by the VRAM pressure governor (`0..=2`).
pub fn auto_texture_drop() -> u32 {
    AUTO_TEXTURE_DROP
        .load(Relaxed)
        .min(u64::from(MOST_TEXTURE_DROP)) as u32
}

/// Active stage (`0..=4`) of the real-time dynamic VRAM pressure governor.
pub fn dynamic_stage() -> u32 {
    DYNAMIC_STAGE.load(Relaxed).min(MAX_DYNAMIC_STAGE)
}

/// Dynamic mip dimension cap (`0` when uncapped, else `2048`/`1024`/`512`)
/// currently requested by the 4-stage VRAM pressure governor.
pub fn auto_max_tex_dim() -> u32 {
    AUTO_MAX_TEX_DIM.load(Relaxed)
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Card budget threshold under which [`may_place`] tightens card copy
/// placement from `80%` to `72%` of budget so real streamed textures keep room.
const PLACE_TIGHT_UNDER: u64 = 9 << 30;

/// Maximum card-memory ceiling for [`may_place`] given live `budget` and
/// whether hardware ray tracing is active:
/// - `< 9 GiB` + RT ON: `64%` (balances RT BLAS/TLAS headroom without starving GPU placement)
/// - `9..12 GiB` + RT ON: `68%`
/// - `< 9 GiB` + RT OFF: `72%`
/// - `>= 9 GiB` + RT OFF (or `>= 12 GiB` + RT ON): `80%`
pub(crate) fn may_place_cap_with_rt(budget: u64, hw_rt: bool) -> u64 {
    if budget > 0 && budget < PLACE_TIGHT_UNDER {
        let pct = if hw_rt { 64 } else { 72 };
        ((u128::from(budget) * pct) / 100) as u64
    } else if hw_rt && budget > 0 && budget < SHARE_UNDER {
        ((u128::from(budget) * 68) / 100) as u64
    } else {
        (budget / 10) * 8
    }
}

/// Output pixel count above which `< 9 GiB` GPUs reserve extra VRAM headroom
/// for high-resolution render targets (`1440p`/`4K`) when placing optional
/// `Pool::Copies` buffers on the card.
const HIGH_RES_PIXELS: u64 = 2_500_000;
const BASE_1080P_PIXELS: u64 = 1920 * 1080;

/// Maximum card-memory ceiling for [`may_place`] given live `budget`,
/// whether hardware ray tracing is active, and output `pixels`:
/// - `< 9 GiB` at `<= 1080p`: `64%` (RT ON) / `72%` (RT OFF)
/// - `< 9 GiB` at `> 2.5 MP` (`1440p`/`4K`): reserves `180 MiB` per extra MP
///   above 1080p (up to `1,200 MiB`) so startup `Pool::Copies` do not crowd out
///   4K render targets (`Pool::Textures` + `Pool::AliasPool`) into WDDM spills
/// - `9..12 GiB` + RT ON: `68%`
/// - `>= 9 GiB` + RT OFF (or `>= 12 GiB` + RT ON): `80%` (untouched)
pub(crate) fn may_place_cap_with_rt_res(budget: u64, hw_rt: bool, pixels: u64) -> u64 {
    let base = may_place_cap_with_rt(budget, hw_rt);
    if budget > 0 && budget < PLACE_TIGHT_UNDER && pixels > HIGH_RES_PIXELS {
        let extra_px = pixels.saturating_sub(BASE_1080P_PIXELS);
        let rt_reserve = ((u128::from(extra_px) * (180u128 << 20)) / 1_000_000)
            .min(1200u128 << 20) as u64;
        // Keep a floor so essential small early copies can still fit while
        // preventing startup bulk copies from spilling 4K render targets.
        let floor = (budget / 3).min(base);
        base.saturating_sub(rt_reserve).max(floor)
    } else {
        base
    }
}

/// Maximum card-memory ceiling for [`may_place`] given live `budget` (`72%`
/// when `0 < budget < 9 GiB`, else `80%`, tightened further when HW RT or high
/// resolution is active on `< 9 GiB` GPUs).
pub(crate) fn may_place_cap(budget: u64) -> u64 {
    may_place_cap_with_rt_res(budget, crate::bvh::hooked(), crate::pager::resolved_output_pixels())
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under `72%` of budget on `< 9 GiB` budgets (`80%` on `>= 9 GiB`). Copies
/// are made as the world loads, before its textures and targets are on the
/// card. With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    reserve_placement(&PLACED_SINCE, f.used, may_place_cap(f.budget), bytes)
}

/// Atomically reserves `bytes` against `placed` so concurrent placement requests
/// cannot race past `limit` once `used` is accounted for.
fn reserve_placement(placed: &AtomicU64, used: u64, limit: u64, bytes: u64) -> bool {
    placed
        .fetch_update(Relaxed, Relaxed, |current| {
            let next = current.checked_add(bytes)?;
            (next <= limit.checked_sub(used)?).then_some(next)
        })
        .is_ok()
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| should_share_for_budget(f.budget))),
    })
}

fn should_share_for_budget(budget: u64) -> bool {
    budget < SHARE_UNDER
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): 10-12 GB cards (~10.5 GiB DXGI budget) share host
/// copies to reclaim ~600-1,170 MiB of duplicate VRAM while 16 GB+ cards
/// keep separate copies.
const SHARE_UNDER: u64 = 12 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all, spare]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {spare} of them empty and kept, {} MB in heaps of one texture",
            mb(crate::texheap::block_size()),
            mb(all.saturating_sub(pooled))
        )
    });
    let dyn_note = match dynamic_stage() {
        0 => String::new(),
        stage => format!(
            "; dynamic VRAM stage {stage} (auto_max_tex_dim={}, auto_texture_drop={})",
            auto_max_tex_dim(),
            auto_texture_drop()
        ),
    };
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB{dyn_note}",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        AUTO_TEXTURE_DROP, DynamicGovernor, Figures, MAX_DYNAMIC_STAGE, MOST_TEXTURE_DROP,
        SHARE_UNDER, SOFT_MAX_DYNAMIC_STAGE, SPARES_ROOM, SPARES_TIGHT, USER_TEXTURE_DROP,
        ask_texture_drop, auto_texture_drop, combine_texture_drop, may_place_cap,
        may_place_cap_with_rt, should_share_for_budget, spare_blocks, spare_blocks_for_block,
        spare_blocks_with_hysteresis, spare_blocks_with_hysteresis_for_block, stage_policy,
        texture_drop,
    };
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::{Duration, Instant};

    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;

    fn figures(budget: u64, used: u64) -> Option<Figures> {
        Some(Figures { budget, system: budget, used })
    }

    #[test]
    fn spare_count_scales_dynamically_with_headroom_and_caps_at_12() {
        // Large headroom caps at SPARES_ROOM (12 blocks = 768 MiB per pool, never 4 GiB).
        assert_eq!(SPARES_ROOM, 12);
        let f_room = figures(16 * GB, 8 * GB);
        assert_eq!(spare_blocks(f_room), SPARES_ROOM);

        // Partial headroom scales proportionally (half headroom / 64 MiB).
        let target = figures(8 * GB, 0).unwrap().target();
        assert_eq!(spare_blocks(figures(8 * GB, target - 1024 * MB)), 8);
        assert_eq!(spare_blocks(figures(8 * GB, target - 512 * MB)), 4);
        assert_eq!(spare_blocks(figures(8 * GB, target - 256 * MB)), SPARES_TIGHT);
    }

    #[test]
    fn few_heaps_are_kept_once_the_use_passes_the_target_or_without_figures() {
        let target = figures(16 * GB, 0).unwrap().target();
        assert_eq!(spare_blocks(figures(16 * GB, target)), SPARES_TIGHT);
        assert_eq!(spare_blocks(figures(16 * GB, target + 1)), SPARES_TIGHT);
        assert_eq!(spare_blocks(figures(16 * GB, 16 * GB)), SPARES_TIGHT);
        assert_eq!(spare_blocks(None), SPARES_TIGHT);
    }

    #[test]
    fn hysteresis_holds_spares_within_256mib_band_and_lowers_past_it() {
        let target = figures(16 * GB, 0).unwrap().target();
        // Start with 12 spares at ample headroom.
        let mut cur = spare_blocks_with_hysteresis(figures(16 * GB, target - 2048 * MB), SPARES_TIGHT);
        assert_eq!(cur, SPARES_ROOM);

        // Dropping headroom from 1536 MiB to 1400 MiB (< 256 MiB past threshold) holds 12.
        cur = spare_blocks_with_hysteresis(figures(16 * GB, target - 1400 * MB), cur);
        assert_eq!(cur, SPARES_ROOM);

        // Dropping >= 256 MiB below threshold lowers smoothly without bouncing back up.
        cur = spare_blocks_with_hysteresis(figures(16 * GB, target - 1270 * MB), cur);
        assert_eq!(cur, 11);
        cur = spare_blocks_with_hysteresis(figures(16 * GB, target - 1350 * MB), cur);
        assert_eq!(cur, 11);

        // Crossing over target immediately drops to SPARES_TIGHT.
        cur = spare_blocks_with_hysteresis(figures(16 * GB, target + 1), cur);
        assert_eq!(cur, SPARES_TIGHT);
    }

    #[test]
    fn tight_32mib_block_spares_and_72pct_may_place_cap_reclaim_vram() {
        let tight_block = 32 * MB;
        let budget = 8 * GB;
        let target = figures(budget, 0).unwrap().target();
        assert_eq!(spare_blocks_for_block(figures(budget, target - 512 * MB), tight_block), 8);
        assert_eq!(spare_blocks_for_block(figures(budget, target - 2048 * MB), tight_block), SPARES_ROOM);
        let cur = spare_blocks_with_hysteresis_for_block(
            figures(budget, target - 512 * MB),
            SPARES_ROOM,
            tight_block,
        );
        assert_eq!(cur, 12);

        // `may_place_cap`: 72% under 9 GiB (64% with RT on), 80% at and above 9 GiB (68% with RT on < 12 GiB).
        assert_eq!(may_place_cap(0), 0);
        assert_eq!(may_place_cap(6 * GB), ((6 * GB as u128 * 72) / 100) as u64);
        assert_eq!(may_place_cap(8 * GB), ((8 * GB as u128 * 72) / 100) as u64);
        assert_eq!(may_place_cap_with_rt(8 * GB, true), ((8 * GB as u128 * 64) / 100) as u64);
        assert_eq!(may_place_cap_with_rt(10 * GB, true), ((10 * GB as u128 * 68) / 100) as u64);
        assert_eq!(may_place_cap((9 * GB) - 1), (((9 * GB - 1) as u128 * 72) / 100) as u64);
        assert_eq!(may_place_cap(9 * GB), (9 * GB / 10) * 8);
        assert_eq!(may_place_cap(12 * GB), (12 * GB / 10) * 8);
    }

    #[test]
    fn stage_policy_maps_all_four_graduated_pressure_stages() {
        assert_eq!(stage_policy(0), (0, 0));
        assert_eq!(stage_policy(1), (2048, 0));
        assert_eq!(stage_policy(2), (1024, 0));
        assert_eq!(stage_policy(3), (1024, 1));
        assert_eq!(stage_policy(4), (512, 2));
    }

    #[test]
    fn alias_share_threshold_covers_12gb_cards_only() {
        assert_eq!(SHARE_UNDER, 12 * GB);
        assert!(should_share_for_budget(10 * GB + 512 * MB));
        assert!(should_share_for_budget(12 * GB - 1));
        assert!(!should_share_for_budget(12 * GB));
        assert!(!should_share_for_budget(16 * GB));
    }

    #[test]
    fn user_and_auto_texture_drop_take_maximum_and_clamp_at_two() {
        assert_eq!(combine_texture_drop(0, 0), 0);
        assert_eq!(combine_texture_drop(1, 0), 1);
        assert_eq!(combine_texture_drop(0, 1), 1);
        assert_eq!(combine_texture_drop(1, 2), 2);
        assert_eq!(combine_texture_drop(2, 1), 2);
        assert_eq!(combine_texture_drop(99, 0), MOST_TEXTURE_DROP);
        assert_eq!(combine_texture_drop(0, 99), MOST_TEXTURE_DROP);

        // Verify live atomics preserve user minimum while allowing auto escalation, then clean up.
        ask_texture_drop(1);
        AUTO_TEXTURE_DROP.store(0, Relaxed);
        assert_eq!(auto_texture_drop(), 0);
        assert_eq!(texture_drop(), 1);
        AUTO_TEXTURE_DROP.store(2, Relaxed);
        assert_eq!(auto_texture_drop(), 2);
        assert_eq!(texture_drop(), 2);
        USER_TEXTURE_DROP.store(0, Relaxed);
        AUTO_TEXTURE_DROP.store(0, Relaxed);
        assert_eq!(texture_drop(), 0);
    }

    #[test]
    fn streaming_pressure_thins_far_bands_first_and_respects_small_card_target_margin() {
        use super::{
            CARD_OVER_MOST, LOWER_FRAMES, MOST_BOUNCES, MOST_PRESSURE, Pressure, RAISE_FRAMES,
            Sample, adaptive_drop,
        };
        let f = |budget: u64| Figures { budget, system: budget, used: 0 };
        assert_eq!(f(5226 * MB).target() >> 20, 5226 - 5226 / 32 - 1);
        assert_eq!(f(4096 * MB).target(), (4096 - 160) * MB);
        assert_eq!(f(6678 * MB).target(), 6678 * MB - (6678 * MB) / 16);
        assert_eq!(f(8 * GB).target(), (8 * GB) - (512 * MB));
        assert_eq!(f(16 * GB).target(), (16 * GB) - (1024 * MB));

        assert_eq!((0..=3).map(|b| adaptive_drop(0, b)).collect::<Vec<_>>(), [0, 0, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(1, b)).collect::<Vec<_>>(), [1, 1, 0, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(2, b)).collect::<Vec<_>>(), [1, 1, 1, 0]);
        assert_eq!((0..=3).map(|b| adaptive_drop(MOST_PRESSURE, b)).collect::<Vec<_>>(), [2, 2, 2, 2]);

        let pressed = Sample { refused: 1000, pool_milli: 1000, card_over: false };
        let calm = Sample { refused: 0, pool_milli: 700, card_over: false };
        let over = Sample { refused: 0, pool_milli: 500, card_over: true };
        let run = |p: &mut Pressure, s: Sample, frames: u32| -> Vec<u32> {
            (0..frames).filter_map(|_| p.step(s)).collect()
        };

        let mut p = Pressure::default();
        assert!(run(&mut p, calm, 1000).is_empty());
        assert_eq!(run(&mut p, over, 1000), (1..=CARD_OVER_MOST).collect::<Vec<_>>());
        assert_eq!(run(&mut p, pressed, RAISE_FRAMES * 2), [3, 4]);
        assert_eq!(run(&mut p, calm, LOWER_FRAMES), [3]);
        assert_eq!(run(&mut p, pressed, RAISE_FRAMES), [4]);
        assert_eq!(p.bounces, 1);
        assert!(p.bounces <= MOST_BOUNCES);
    }

    #[test]
    fn dynamic_governor_steps_up_over_budget_and_enforces_cooldown_and_cap() {
        let mut gov = DynamicGovernor::new();
        let t0 = Instant::now();
        let budget = 6535 * MB;
        let over_budget = figures(budget, budget + 100 * MB);

        // < 2s over DXGI budget does not step yet.
        assert_eq!(gov.step(over_budget, t0), None);
        assert_eq!(gov.step(over_budget, t0 + Duration::from_millis(1999)), None);
        // >= 2s sustained over DXGI budget steps 0 -> 1.
        assert_eq!(
            gov.step(over_budget, t0 + Duration::from_secs(2)),
            Some((0, 1, "over DXGI budget"))
        );

        // Hard over-budget cooldown (4s) prevents stepping again at 2s+3s, then escalates 1 -> 2 -> 3 -> 4.
        let mut cur_t = t0 + Duration::from_secs(2);
        assert_eq!(gov.step(over_budget, cur_t + Duration::from_millis(500)), None);
        assert_eq!(gov.step(over_budget, cur_t + Duration::from_secs(3)), None);
        assert_eq!(
            gov.step(over_budget, cur_t + Duration::from_secs(4)),
            Some((1, 2, "over DXGI budget"))
        );
        cur_t += Duration::from_secs(4);
        assert_eq!(gov.step(over_budget, cur_t + Duration::from_secs(1)), None);
        assert_eq!(
            gov.step(over_budget, cur_t + Duration::from_secs(4)),
            Some((2, 3, "over DXGI budget"))
        );
        cur_t += Duration::from_secs(4);
        assert_eq!(gov.step(over_budget, cur_t + Duration::from_secs(1)), None);
        assert_eq!(
            gov.step(over_budget, cur_t + Duration::from_secs(4)),
            Some((3, 4, "over DXGI budget"))
        );

        // Capped at MAX_DYNAMIC_STAGE (4).
        let t_end = cur_t + Duration::from_secs(4);
        assert_eq!(gov.step(over_budget, t_end + Duration::from_secs(10)), None);
        assert_eq!(gov.stage, MAX_DYNAMIC_STAGE);
    }

    #[test]
    fn dynamic_governor_steps_up_on_sustained_soft_over_target_with_cooldown() {
        let mut gov = DynamicGovernor::new();
        let t0 = Instant::now();
        let budget = 8 * GB;
        let target = figures(budget, 0).unwrap().target();
        let over_target = figures(budget, target + 64 * MB);

        // Transient spike under 5s resets when returning to neutral band.
        assert_eq!(gov.step(over_target, t0), None);
        assert_eq!(gov.step(over_target, t0 + Duration::from_secs(4)), None);
        assert_eq!(gov.step(figures(budget, target), t0 + Duration::from_secs(4) + Duration::from_millis(100)), None);

        // Sustained >= 5s over target steps 0 -> 1.
        let t1 = t0 + Duration::from_secs(5);
        assert_eq!(gov.step(over_target, t1), None);
        assert_eq!(gov.step(over_target, t1 + Duration::from_secs(4)), None);
        assert_eq!(
            gov.step(over_target, t1 + Duration::from_secs(5)),
            Some((0, 1, "sustained over VRAM target"))
        );

        // Soft over-target pressure (still below real DXGI budget) MUST cap at Stage 1 (2048px)
        // and never degrade into Stage 2/3/4 (1024px / mip drops) until `used > budget`.
        let t_hold = t1 + Duration::from_secs(5);
        assert_eq!(gov.step(over_target, t_hold + Duration::from_secs(6)), None);
        assert_eq!(gov.step(over_target, t_hold + Duration::from_secs(30)), None);
        assert_eq!(gov.stage, SOFT_MAX_DYNAMIC_STAGE);

        // Once genuinely over DXGI budget (`used > budget`), hard escalation still steps 1 -> 2 -> 3 -> 4.
        let over_budget = figures(budget, budget + 64 * MB);
        let mut cur_t = t_hold + Duration::from_secs(31);
        for expected in [(1, 2), (2, 3), (3, 4)] {
            assert_eq!(gov.step(over_budget, cur_t), None);
            cur_t += Duration::from_secs(4);
            assert_eq!(
                gov.step(over_budget, cur_t),
                Some((expected.0, expected.1, "over DXGI budget"))
            );
            cur_t += Duration::from_secs(1);
        }
        assert_eq!(gov.stage, MAX_DYNAMIC_STAGE);
    }

    #[test]
    fn dynamic_governor_holds_neutral_band_and_recovers_only_after_15s_headroom() {
        let mut gov = DynamicGovernor::new();
        let t0 = Instant::now();
        let budget = 8 * GB;
        let target = figures(budget, 0).unwrap().target();
        // On 8 GiB: target = 7680 MiB, recovery_margin = 1024 MiB -> recovery <= 7168 MiB.
        let neutral = figures(budget, target - 128 * MB);
        let recovered = figures(budget, budget - 1100 * MB);

        // Drive governor to stage 4.
        let mut t = t0;
        for expected in [(0, 1), (1, 2), (2, 3), (3, 4)] {
            assert_eq!(gov.step(figures(budget, budget + MB), t), None);
            t += Duration::from_secs(4);
            assert_eq!(
                gov.step(figures(budget, budget + MB), t),
                Some((expected.0, expected.1, "over DXGI budget"))
            );
        }

        // Neutral band holds steady with zero oscillation even over 60 seconds.
        let t1 = t + Duration::from_secs(1);
        assert_eq!(gov.step(neutral, t1), None);
        assert_eq!(gov.step(neutral, t1 + Duration::from_secs(60)), None);
        assert_eq!(gov.stage, 4);

        // Interruption by neutral band resets the 15s recovery timer.
        let t2 = t1 + Duration::from_secs(61);
        assert_eq!(gov.step(recovered, t2), None);
        assert_eq!(gov.step(recovered, t2 + Duration::from_secs(14)), None);
        assert_eq!(gov.step(neutral, t2 + Duration::from_secs(14) + Duration::from_millis(500)), None);

        // Continuous 15s recovery steps 4 -> 3 -> 2 -> 1 -> 0 cleanly.
        let mut rec_t = t2 + Duration::from_secs(15);
        for expected in [(4, 3), (3, 2), (2, 1), (1, 0)] {
            assert_eq!(gov.step(recovered, rec_t), None);
            assert_eq!(gov.step(recovered, rec_t + Duration::from_secs(14)), None);
            assert_eq!(
                gov.step(recovered, rec_t + Duration::from_secs(15)),
                Some((expected.0, expected.1, "VRAM headroom recovered"))
            );
            rec_t += Duration::from_secs(15);
        }
        assert_eq!(gov.stage, 0);

        // Zero or missing figures clear sustained timers and do nothing.
        assert_eq!(gov.step(None, rec_t + Duration::from_secs(1)), None);
        assert_eq!(gov.step(figures(0, 0), rec_t + Duration::from_secs(2)), None);
    }

    #[test]
    fn only_one_racing_request_can_take_the_last_bytes() {
        use super::{AtomicU64, Relaxed, reserve_placement};
        let placed = AtomicU64::new(0);
        let barrier = std::sync::Barrier::new(8);
        let winners = std::thread::scope(|s| {
            let workers: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        reserve_placement(&placed, 16, 24, 8)
                    })
                })
                .collect();
            workers.into_iter().map(|w| usize::from(w.join().unwrap())).sum::<usize>()
        });
        assert_eq!(winners, 1);
        assert_eq!(placed.load(Relaxed), 8);
        assert!(!reserve_placement(&placed, 25, 24, 0));
        assert!(!reserve_placement(&placed, 0, u64::MAX, u64::MAX));
        assert_eq!(placed.load(Relaxed), 8);
    }
}
