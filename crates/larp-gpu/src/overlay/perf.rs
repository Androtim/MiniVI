//! The performance panel, in the output's top left corner
//! ([`super::show_in_corner`]): the title's frame rate and frame time over
//! the last second (with the rate frame generation presents at, while it
//! runs, in brackets after the title's) and a graph of the last frames'
//! times, the same pair
//! for the slowest hundredth and thousandth of the last minute's frames and
//! for its longest frame, the active bottleneck (`Limit`), process CPU use and
//! submission preparation time (`CPU`), how busy the card is and what a frame
//! copies (`GPU`),
//! the process's private working set and commit (`RAM`) and the card's memory
//! (the card's as use / the limit of the
//! kept textures / budget), what of the card's memory each of the layer's
//! pools holds (`crate::hostmem`), and the host pipelines made and being
//! made. Toggled with F3 (`larp_hle`'s
//! gameinput), shown from the start with `LARP_PERF_OVERLAY=1`. The
//! settings menu, in the middle, shows beside it.
//!
//! Hidden, a present reads one atomic here. Shown, each of the title's
//! frames at the host's present notes its time ([`frame`]), and four times a
//! second the panel is made anew from counts kept elsewhere: atomics, the
//! frame line's per-second figures ([`second`]) and the system's memory
//! and process-time queries; no lock of the submission path is taken.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

/// Optional build version stamp shown in the performance overlay (`MiniXS v2.1.x (<sha>)`).
static BUILD_LABEL: OnceLock<String> = OnceLock::new();

/// Sets the build stamp displayed inside the F3 performance overlay. Later calls are ignored.
pub fn set_build_label(label: impl Into<String>) {
    let _ = BUILD_LABEL.set(label.into());
}

/// Display mode for the F3 performance overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    Full = 1,
    Mini = 2,
}

impl Mode {
    /// Parses `LARP_PERF_OVERLAY` / `settings.ini` values.
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" | "none" => Self::Off,
            "mini" | "small" | "compact" | "simple" | "2" => Self::Mini,
            _ => Self::Full,
        }
    }

    /// Canonical config value (`"0"`, `"1"`, `"mini"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Full => "1",
            Self::Mini => "mini",
        }
    }

    /// Next mode in the `F3` cycle: `Off -> Full -> Mini -> Off`.
    pub const fn next_cycle(self) -> Self {
        match self {
            Self::Off => Self::Full,
            Self::Full => Self::Mini,
            Self::Mini => Self::Off,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Full,
            2 => Self::Mini,
            _ => Self::Off,
        }
    }
}

const MODE_UNREAD: u8 = u8::MAX;
static MODE: AtomicU8 = AtomicU8::new(MODE_UNREAD);
/// Bumped each time the panel transitions from hidden (`Off`) to visible so the
/// sampler resets stale frame times cleanly.
static EPOCH: AtomicU32 = AtomicU32::new(1);

/// Active overlay mode, lazily initialized from `LARP_PERF_OVERLAY`.
pub fn mode() -> Mode {
    let m = MODE.load(Ordering::Acquire);
    if m != MODE_UNREAD {
        return Mode::from_u8(m);
    }
    let initial = std::env::var("LARP_PERF_OVERLAY")
        .ok()
        .map_or(Mode::Off, |v| Mode::parse(&v));
    let _ = MODE.compare_exchange(MODE_UNREAD, initial as u8, Ordering::AcqRel, Ordering::Acquire);
    Mode::from_u8(MODE.load(Ordering::Acquire))
}

/// Switches the performance overlay directly to `next` (used by the F10 menu).
pub fn set_mode(next: Mode) {
    let _ = mode();
    let mut held = sampler::lock();
    let prev = Mode::from_u8(MODE.swap(next as u8, Ordering::AcqRel));
    match next {
        Mode::Off => super::hide_corner(),
        Mode::Full | Mode::Mini => {
            if prev == Mode::Off {
                EPOCH.fetch_add(1, Ordering::AcqRel);
            } else if let Some(s) = held.as_mut() {
                // Force immediate redraw on the next present when switching Full <-> Mini.
                s.force_refresh();
            }
        }
    }
}

/// Cycles the performance overlay: `Off -> Full -> Mini -> Off`.
pub fn toggle() {
    let next = mode().next_cycle();
    set_mode(next);
}

/// Swap chain presents so far, on either path (the title's frames, and
/// frame generation's own with them).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// A swap chain present was made.
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// The frame line's figures of its last second, as f32 bits (NaN before
/// the first): the card's busy share in percent, the megabytes of title
/// memory a frame copied, and the CPU submission preparation time in ms/frame.
static BUSY: AtomicU32 = AtomicU32::new(u32::MAX);
static COPIED: AtomicU32 = AtomicU32::new(u32::MAX);
static PREP_MS: AtomicU32 = AtomicU32::new(u32::MAX);

/// The frame line's figures of the second just counted (`host`'s meter).
pub(crate) fn second(busy_percent: f64, copied_mb: f64, prep_ms: f64) {
    BUSY.store((busy_percent as f32).to_bits(), Ordering::Relaxed);
    COPIED.store((copied_mb as f32).to_bits(), Ordering::Relaxed);
    PREP_MS.store((prep_ms as f32).to_bits(), Ordering::Relaxed);
}

pub(crate) use sampler::frame;

mod sampler {
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use super::super::{Band, Panel, Row, Span, Tone};
    use crate::hostmem::{Place, Pool};
    use super::{BUSY, COPIED, EPOCH, MODE, Mode, Ordering, PREP_MS, PRESENTS, mode};

    /// The panel's width in characters. The graph has a bar for each three
    /// pixels of it before scaling ([`GRAPH`] frames).
    const COLUMNS: u16 = 30;
    const GRAPH: usize = COLUMNS as usize * 4;
    /// How often the panel is made anew.
    const REFRESH: Duration = Duration::from_millis(250);
    /// The frames the rate and the time are of: the last second's.
    const RATE_OVER_MS: f32 = 1000.0;
    /// The frames the lows and the longest frame are of: the last minute's.
    const LOWS_OVER_MS: f32 = 60_000.0;
    /// The lows have a figure from this many frames on.
    const LOWS_LEAST: usize = 100;
    /// The samples of the presents' count the presented rate is over (the
    /// last second's, at [`REFRESH`]).
    const PRESENT_SAMPLES: usize = 5;

    /// What the panel is made from, kept while it shows.
    pub(super) struct Sampler {
        /// The [`EPOCH`] it was started at: shown again after being hidden, it starts anew.
        epoch: u32,
        last: Instant,
        /// The last frames' times, milliseconds, oldest first.
        times: VecDeque<f32>,
        /// The times of the last [`LOWS_OVER_MS`] of frames, oldest first,
        /// and their sum.
        minute: VecDeque<f32>,
        minute_ms: f32,
        refreshed: Option<Instant>,
        /// Forces the next present to redraw immediately (e.g. Full <-> Mini switch).
        dirty: bool,
        /// The presents' count at the last refreshes, oldest first.
        presents: VecDeque<(Instant, u64)>,
        times_scratch: Vec<f32>,
        minute_scratch: Vec<f32>,
        cpu: CpuMeter,
    }

    impl Sampler {
        pub(super) fn force_refresh(&mut self) {
            self.dirty = true;
        }
    }

    /// Process CPU utilization sampler (total `GetProcessTimes` kernel+user
    /// delta over wall-clock delta divided by logical core count).
    struct CpuMeter {
        #[cfg(windows)]
        last: Option<(Instant, u64)>,
        #[cfg(windows)]
        percent: Option<f32>,
        #[cfg(windows)]
        cores: usize,
    }

    impl CpuMeter {
        fn new() -> Self {
            Self {
                #[cfg(windows)]
                last: None,
                #[cfg(windows)]
                percent: None,
                #[cfg(windows)]
                cores: std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
            }
        }

        #[cfg(windows)]
        fn sample(&mut self, now: Instant) -> Option<f32> {
            const FIRST_INTERVAL: Duration = Duration::from_millis(200);
            const STEADY_INTERVAL: Duration = Duration::from_millis(950);
            let min_dt = if self.percent.is_none() { FIRST_INTERVAL } else { STEADY_INTERVAL };
            if let Some((prev_at, _)) = self.last
                && now.duration_since(prev_at) < min_dt
            {
                return self.percent;
            }
            let total_100ns = process_cpu_100ns()?;
            if let Some((prev_at, prev_100ns)) = self.last {
                let dt = now.duration_since(prev_at);
                if let Some(pct) = cpu_percent(total_100ns.saturating_sub(prev_100ns), dt, self.cores) {
                    self.percent = Some(pct);
                }
            }
            self.last = Some((now, total_100ns));
            self.percent
        }

        #[cfg(not(windows))]
        fn sample(&mut self, _now: Instant) -> Option<f32> {
            None
        }
    }

    /// Converts a `GetProcessTimes` kernel+user delta (100 ns units) over
    /// `wall_elapsed` across `logical_cores` into a clamped `0..=100%` share.
    fn cpu_percent(delta_100ns: u64, wall_elapsed: Duration, logical_cores: usize) -> Option<f32> {
        let wall_secs = wall_elapsed.as_secs_f64();
        if !wall_secs.is_finite() || wall_secs <= 0.0 || logical_cores == 0 {
            return None;
        }
        let cpu_secs = delta_100ns as f64 * 1e-7;
        let pct = (cpu_secs / (wall_secs * logical_cores as f64)) * 100.0;
        pct.is_finite().then(|| (pct as f32).clamp(0.0, 100.0))
    }

    #[cfg(windows)]
    fn process_cpu_100ns() -> Option<u64> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: querying our own process with four valid out pointers.
        let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
        if ok == 0 {
            return None;
        }
        let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        Some(ticks(kernel).saturating_add(ticks(user)))
    }

    static SAMPLER: Mutex<Option<Sampler>> = Mutex::new(None);

    pub(super) fn lock() -> MutexGuard<'static, Option<Sampler>> {
        SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One of the title's frames reached the host's present (on either
    /// path).
    pub(crate) fn frame() {
        if mode() == Mode::Off {
            return;
        }
        let mut held = lock();
        let active = Mode::from_u8(MODE.load(Ordering::Acquire));
        if active == Mode::Off {
            return;
        }
        let epoch = EPOCH.load(Ordering::Acquire);
        let now = Instant::now();
        if held.as_ref().is_none_or(|s| s.epoch != epoch) {
            *held = Some(Sampler {
                epoch,
                last: now,
                times: VecDeque::with_capacity(GRAPH + 1),
                minute: VecDeque::new(),
                minute_ms: 0.0,
                refreshed: None,
                dirty: true,
                presents: VecDeque::with_capacity(PRESENT_SAMPLES + 1),
                times_scratch: Vec::with_capacity(GRAPH + 1),
                minute_scratch: Vec::new(),
                cpu: CpuMeter::new(),
            });
        }
        let s = held.as_mut().expect("made above");
        if s.refreshed.is_some() {
            let ms = now.duration_since(s.last).as_secs_f32() * 1000.0;
            s.times.push_back(ms);
            if s.times.len() > GRAPH {
                s.times.pop_front();
            }
            s.minute.push_back(ms);
            s.minute_ms += ms;
            while s.minute.len() > 1 && s.minute_ms - s.minute[0] >= LOWS_OVER_MS {
                s.minute_ms -= s.minute.pop_front().unwrap_or(0.0);
            }
        }
        s.last = now;
        if !s.dirty && s.refreshed.is_some_and(|at| now.duration_since(at) < REFRESH) {
            return;
        }
        s.dirty = false;
        s.refreshed = Some(now);
        s.presents.push_back((now, PRESENTS.load(Ordering::Relaxed)));
        if s.presents.len() > PRESENT_SAMPLES {
            s.presents.pop_front();
        }
        let panel = match active {
            Mode::Mini => s.mini_panel(),
            Mode::Full | Mode::Off => s.panel(now),
        };
        super::super::show_in_corner(panel);
    }

    fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
        Span {
            column,
            text: text.into(),
            tone,
        }
    }

    /// A span that ends at the panel's right edge.
    fn right(text: impl Into<String>, tone: Tone) -> Span {
        let text = text.into();
        span(COLUMNS.saturating_sub(larp_core::i18n::display_width(&text) as u16), text, tone)
    }

    /// A row of a label at the left and its value at the right.
    fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
        Row {
            band: Band::Plain,
            spans: vec![span(0, label, Tone::Dim), right(value, tone)],
        }
    }

    /// A frame time as the rate it makes and itself, in the columns every
    /// such row shares: "<rate> fps  <time> ms", the time with a decimal
    /// under 100 ms.
    fn rate_and_time(ms: f32) -> String {
        let time = if ms < 99.95 { format!("{ms:.1}") } else { format!("{ms:.0}") };
        format!("{:>3.0} fps {time:>6} ms", 1000.0 / ms.max(0.001))
    }

    fn gb(bytes: u64) -> f64 {
        bytes as f64 / f64::from(1u32 << 30)
    }

    /// A size as the pools' rows give it: GB with a decimal from 1 GB on,
    /// else MB.
    fn size(bytes: u64) -> String {
        if bytes >= 1 << 30 { format!("{:.1} GB", gb(bytes)) } else { format!("{} MB", bytes >> 20) }
    }

    fn dynamic_stage_tag(stage: u32) -> Option<&'static str> {
        match stage {
            0 => None,
            1 => Some("[2K]"),
            2 => Some("[1K]"),
            3 => Some("[1K-1]"),
            _ => Some("[512-2]"),
        }
    }

    fn append_stream_row_with_stage(
        rows: &mut Vec<Row>,
        budget: Option<(u64, crate::pager::BudgetSource)>,
        dyn_stage: u32,
    ) {
        let tag = dynamic_stage_tag(dyn_stage);
        match (budget, tag) {
            (Some((bytes, source)), None) => {
                rows.push(line("Stream", crate::pager::format_stream_budget(bytes, source), Tone::Value));
            }
            (Some((bytes, source)), Some(tag)) => {
                let base = crate::pager::format_stream_budget(bytes, source);
                let text = if base.len() + 1 + tag.len() < usize::from(COLUMNS) - "Stream".len() {
                    format!("{base} {tag}")
                } else {
                    format!("{base}{tag}")
                };
                rows.push(line("Stream", text, Tone::Fixed));
            }
            (None, None) => {}
            (None, Some(tag)) => {
                rows.push(line("Stream", tag, Tone::Fixed));
            }
        }
    }

    /// A pool's colour, distinct from the others' on the panel's dark
    /// ground.
    fn colour(pool: Pool) -> [u8; 3] {
        match pool {
            Pool::Streamed => [86, 156, 255],
            Pool::Textures => [255, 146, 72],
            Pool::Copies => [96, 206, 124],
            Pool::FedHeap => [236, 206, 76],
            Pool::Geometry => [184, 124, 255],
            Pool::RayTracing => [255, 98, 124],
            Pool::Bind => [80, 214, 214],
            Pool::FrameGen => [244, 124, 206],
            Pool::Sharpen => [140, 232, 176],
            Pool::Upload => [168, 196, 92],
            Pool::ReadBack => [204, 164, 126],
            Pool::Diagnostics => [164, 164, 196],
            Pool::AliasPool => [226, 232, 120],
        }
    }

    /// The rate frame generation presents at, in the head.
    const GENERATED: [u8; 3] = [132, 204, 148];

    /// The free space of the layer's heaps, what is under [`ROW_LEAST`]
    /// together, and the card's memory no pool names.
    const FREE: [u8; 3] = [112, 132, 162];
    const OTHER: [u8; 3] = [136, 140, 150];
    const UNNAMED: [u8; 3] = [84, 92, 110];

    /// A pool with less than this on the card has no row of its own.
    const ROW_LEAST: u64 = 64 << 20;

    /// The card's memory by the layer's pools, under the `VRAM` row: a bar
    /// of the pools and the free space of the layer's heaps stacked,
    /// largest first, and the memory no pool names after them, on a scale
    /// whose whole width is the larger of `budget` and `used` (or of what
    /// the pools hold), with a mark at the budget; then, largest first, a
    /// row for each of these of [`ROW_LEAST`] or more, its name in its
    /// colour and its size, with a bar of its share of the same scale
    /// under it; the smaller ones, whatever they are, in one row.
    fn memory(rows: &mut Vec<Row>, budget: u64, used: u64) {
        let a = crate::hostmem::now();
        let mut parts: Vec<(&str, u64, [u8; 3])> =
            a.largest(Place::Card).into_iter().map(|(p, bytes)| (p.name(), bytes, colour(p))).collect();
        if a.free[Place::Card as usize] > 0 {
            parts.push((larp_core::i18n::text("perf.heaps_free"), a.free[Place::Card as usize], FREE));
        }
        parts.sort_by_key(|&(_, bytes, _)| std::cmp::Reverse(bytes));
        let named = a.total(Place::Card);
        let unnamed = used.saturating_sub(named);
        let scale = budget.max(used).max(named).max(1);
        let share = |bytes: u64| (u128::from(bytes) * u128::from(u16::MAX) / u128::from(scale)) as u16;
        let meter = |parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8| Row {
            band: Band::Meter { parts, mark, thick },
            spans: Vec::new(),
        };
        let stacked = parts.iter().map(|&(_, bytes, c)| (share(bytes), c)).chain([(share(unnamed), UNNAMED)]).collect();
        rows.push(meter(stacked, Some(share(budget)), 4));
        if unnamed > 0 {
            let at = parts.iter().position(|p| p.1 < unnamed).unwrap_or(parts.len());
            parts.insert(at, (larp_core::i18n::text("perf.unnamed_vram"), unnamed, UNNAMED));
        }
        let small: u64 = parts.iter().filter(|p| p.1 < ROW_LEAST).map(|p| p.1).sum();
        parts.retain(|p| p.1 >= ROW_LEAST);
        if small > 0 {
            parts.push((larp_core::i18n::text("perf.smaller_pools"), small, OTHER));
        }
        for (name, bytes, c) in parts {
            // The remainder's name in the panel's dim tone: its colour is
            // dimmer, as its bar's place is.
            let tone = if c == UNNAMED { Tone::Dim } else { Tone::Rgb(c) };
            let spans = vec![span(0, name, tone), right(size(bytes), Tone::Text)];
            rows.push(Row { band: Band::Plain, spans });
            rows.push(meter(vec![(share(bytes), c)], None, 2));
        }
    }

    #[derive(Debug, Clone, Copy, Default)]
    struct BottleneckInput {
        vram_used: u64,
        vram_target: u64,
        vram_budget: u64,
        shared_used: u64,
        dynamic_stage: u32,
        pipelines_making: u64,
        fps: Option<f32>,
        cap_fps: Option<f32>,
        gpu_busy: f32,
    }

    /// Classifies the primary frame-time limiter in priority order (clearest cause first).
    fn classify_bottleneck(input: BottleneckInput) -> (&'static str, Tone) {
        const TWO_GIB: u64 = 2 << 30;
        let vram_over_budget = input.vram_budget > 0 && input.vram_used > input.vram_budget;
        let vram_high_stage =
            input.vram_budget > 0 && input.vram_used > input.vram_target && input.dynamic_stage >= 3;
        let vram_spilling =
            input.vram_target > 0 && input.shared_used >= TWO_GIB && input.vram_used >= input.vram_target;
        if vram_over_budget || vram_high_stage || vram_spilling {
            return ("VRAM!", Tone::Rgb([255, 110, 96]));
        }
        if input.pipelines_making > 0 {
            return ("Shaders", Tone::Fixed);
        }
        if let (Some(fps), Some(cap)) = (input.fps, input.cap_fps)
            && fps.is_finite()
            && cap.is_finite()
            && cap > 0.0
            && fps >= (cap - 2.0).max(0.5)
        {
            return ("FPS cap", Tone::Dim);
        }
        if !input.gpu_busy.is_finite() {
            return ("--", Tone::Dim);
        }
        if input.gpu_busy >= 90.0 {
            ("GPU", Tone::Now)
        } else if input.gpu_busy < 85.0 {
            ("CPU", Tone::Value)
        } else {
            ("GPU/CPU", Tone::Text)
        }
    }

    fn format_cpu_value(cpu_percent: Option<f32>, prep_ms: f32) -> Option<String> {
        let prep_ok = prep_ms.is_finite() && prep_ms >= 0.0;
        match (cpu_percent.filter(|p| p.is_finite()), prep_ok) {
            (Some(cpu), true) => Some(format!("{cpu:.0}%  {prep_ms:.1} ms/frame")),
            (None, true) => Some(format!("{prep_ms:.1} ms/frame")),
            (Some(cpu), false) => Some(format!("{cpu:.0}%")),
            (None, false) => None,
        }
    }

    fn format_ram_value(resident_bytes: u64, commit_bytes: u64) -> String {
        if commit_bytes > 0 {
            format!("{:.1} GB ({:.1} cmt)", gb(resident_bytes), gb(commit_bytes))
        } else {
            format!("{:.1} GB", gb(resident_bytes))
        }
    }

    fn format_mini_memory_row(vram: Option<[u64; 4]>, resident_bytes: u64) -> Row {
        let ram_text = format!("RAM {:.1}G", gb(resident_bytes));
        let mut spans = Vec::with_capacity(2);
        if let Some(g) = vram {
            let tone = if g[1] > g[0] { Tone::Fixed } else { Tone::Value };
            spans.push(span(0, format!("VRAM {:.1}/{:.1}G", gb(g[1]), gb(g[0])), tone));
        } else {
            spans.push(span(0, "VRAM -", Tone::Dim));
        }
        spans.push(right(ram_text, Tone::Value));
        Row { band: Band::Plain, spans }
    }

    /// Computes the Frame-Generation displayed FPS when any FG backend is active:
    /// - XeSS FG (`xefg`): swapchain `presents` counts title frames → multiply by `shown_each`.
    /// - Streamline DLSS-G (`slfg`): proxied swapchain `presents` counts title frames → multiply by `shown_per_frame`.
    /// - MFG Unlocker / FSR FG (`dlssfg`): swapchain `presents` already counts every shown frame → use `rate` directly.
    fn compute_shown_fg_fps(rate: f64, xess_shown: Option<u32>, sl_shown: u32, dlss_gen_each: u32) -> Option<f64> {
        if let Some(shown_each) = xess_shown.filter(|&m| m > 1) {
            return Some(rate * f64::from(shown_each));
        }
        if sl_shown > 1 {
            return Some(rate * f64::from(sl_shown));
        }
        if dlss_gen_each > 0 {
            return Some(rate);
        }
        None
    }

    impl Sampler {
        fn shown_fg_fps(&self) -> Option<f64> {
            let (t0, c0) = *self.presents.front()?;
            let (t1, c1) = *self.presents.back()?;
            if t1 <= t0 {
                return None;
            }
            let rate = (c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64();
            let xess = crate::xefg::status().map(|(_, shown_each)| shown_each);
            let sl_shown = crate::slfg::shown_per_frame();
            let each = crate::dlssfg::generated_each();
            compute_shown_fg_fps(rate, xess, sl_shown, each)
        }

        /// Compact 3-row performance HUD (`LARP_PERF_OVERLAY=mini` or second F3 tap):
        /// FPS (+ FG) & ms, 1% low & bottleneck, VRAM & RAM (plus shaders if compiling).
        fn mini_panel(&mut self) -> Panel {
            let shown = self.shown_fg_fps();
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let mut head = Vec::new();
            if n > 0 {
                let rate = format!("{:.0}", n as f32 * 1000.0 / sum);
                let mut after = rate.chars().count() as u16 * 2 + 1;
                head.push(span(0, rate, Tone::Heading));
                if let Some(shown) = shown {
                    let shown = format!("({shown:.0})");
                    let width = shown.chars().count() as u16;
                    head.push(span(after, shown, Tone::Rgb(GENERATED)));
                    after += width + 1;
                }
                head.push(span(after, "fps", Tone::Dim));
                head.push(right(format!("{:.1} ms", sum / n as f32), Tone::Value));
            } else {
                head.push(span(0, "-", Tone::Dim));
                head.push(span(3, "fps", Tone::Dim));
            }
            let mut rows = vec![Row { band: Band::Head, spans: head }];

            // Row 2: 1% low (left) + active bottleneck (right).
            self.minute_scratch.clear();
            self.minute_scratch.extend(self.minute.iter().copied());
            let count = self.minute_scratch.len();
            let low_text = if count >= LOWS_LEAST {
                let k01 = ((count as f32 * 0.01).ceil() as usize).max(1).min(count);
                self.minute_scratch.select_nth_unstable_by(k01 - 1, |a, b| b.total_cmp(a));
                let low_1 = self.minute_scratch[..k01].iter().sum::<f32>() / k01 as f32;
                format!("1% {:>3.0} fps", 1000.0 / low_1.max(0.001))
            } else {
                "1%  -".to_owned()
            };
            let [_, _, making, waiting] = crate::pipeline::host_counts();
            let busy = f32::from_bits(BUSY.load(Ordering::Relaxed));
            let vram = crate::host::host().and_then(|h| h.video_memory_groups());
            let target = vram.map(|g| crate::cardmem::figures().map_or(g[0][0], |f| f.target()));
            let dyn_stage = crate::cardmem::dynamic_stage();
            let fps = (n > 0 && sum > 0.0).then(|| n as f32 * 1000.0 / sum);
            let (limit_label, limit_tone) = classify_bottleneck(BottleneckInput {
                vram_used: vram.map_or(0, |g| g[0][1]),
                vram_target: target.unwrap_or(0),
                vram_budget: vram.map_or(0, |g| g[0][0]),
                shared_used: vram.map_or(0, |g| g[1][1]),
                dynamic_stage: dyn_stage,
                pipelines_making: making.max(waiting),
                fps,
                cap_fps: crate::frame::cap_fps(),
                gpu_busy: busy,
            });
            rows.push(Row {
                band: Band::Plain,
                spans: vec![span(0, low_text, Tone::Dim), right(limit_label, limit_tone)],
            });

            // Row 3: VRAM & RAM.
            rows.push(format_mini_memory_row(
                vram.map(|g| g[0]),
                crate::host::private_resident(),
            ));

            // Optional Row 4: shader compilation indicator while active.
            if waiting > 0 {
                let queued = waiting.saturating_sub(making);
                rows.push(line(
                    larp_core::i18n::text("perf.compiling"),
                    larp_core::i18n::format("perf.compiling_detail", &[&making, &queued]),
                    Tone::Fixed,
                ));
            }
            Panel { columns: COLUMNS, rows }
        }

        fn panel(&mut self, now: Instant) -> Panel {
            // The title's frames: the last second's rate, large, and its
            // frame time; after the rate, in brackets, what the swap chain
            // was given while frame generation runs.
            let shown = self.shown_fg_fps();
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let longest = self.times.iter().copied().fold(0.0f32, f32::max);
            let mut head = Vec::new();
            if n > 0 {
                let rate = format!("{:.0}", n as f32 * 1000.0 / sum);
                let mut after = rate.chars().count() as u16 * 2 + 1;
                head.push(span(0, rate, Tone::Heading));
                if let Some(shown) = shown {
                    let shown = format!("({shown:.0})");
                    let width = shown.chars().count() as u16;
                    head.push(span(after, shown, Tone::Rgb(GENERATED)));
                    after += width + 1;
                }
                head.push(span(after, "fps", Tone::Dim));
                head.push(right(format!("{:.1} ms", sum / n as f32), Tone::Value));
            } else {
                head.push(span(0, "-", Tone::Dim));
                head.push(span(3, "fps", Tone::Dim));
            }
            let mut rows = vec![Row { band: Band::Head, spans: head }];
            // The frames' times, a bar each, the top of the graph the
            // longest (at least 33.3 ms, a frame at 30 fps); one more than
            // half again as long as the median is a hitch.
            self.times_scratch.clear();
            self.times_scratch.extend(self.times.iter().copied());
            let median = if self.times_scratch.is_empty() {
                0.0
            } else {
                let mid = self.times_scratch.len() / 2;
                let (_, median, _) = self.times_scratch.select_nth_unstable_by(mid, f32::total_cmp);
                *median
            };
            let top = longest.max(1000.0 / 30.0);
            let bars = self
                .times
                .iter()
                .map(|&ms| {
                    let tone = if ms > 1.5 * median { Tone::Fixed } else { Tone::Value };
                    ((ms / top * 255.0).clamp(0.0, 255.0) as u8, tone)
                })
                .collect();
            rows.push(Row {
                band: Band::Bars(bars),
                spans: Vec::new(),
            });
            // The last minute's frames: the slowest hundredth and the
            // slowest thousandth of them, each as the mean of those
            // frames' times (at least one frame), and the longest.
            self.minute_scratch.clear();
            self.minute_scratch.extend(self.minute.iter().copied());
            let count = self.minute_scratch.len();
            if count >= LOWS_LEAST {
                let k01 = ((count as f32 * 0.01).ceil() as usize).max(1).min(count);
                self.minute_scratch.select_nth_unstable_by(k01 - 1, |a, b| b.total_cmp(a));
                let low_1 = self.minute_scratch[..k01].iter().sum::<f32>() / k01 as f32;
                let k001 = ((count as f32 * 0.001).ceil() as usize).max(1).min(count);
                self.minute_scratch[..k01].select_nth_unstable_by(k001 - 1, |a, b| b.total_cmp(a));
                let low_01 = self.minute_scratch[..k001].iter().sum::<f32>() / k001 as f32;
                let longest_minute = self.minute_scratch[..k001].iter().copied().fold(0.0f32, f32::max);
                rows.push(line(larp_core::i18n::text("perf.1pct_low"), rate_and_time(low_1), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.01pct_low"), rate_and_time(low_01), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.longest"), rate_and_time(longest_minute), Tone::Dim));
            } else {
                for key in ["perf.1pct_low", "perf.01pct_low", "perf.longest"] {
                    rows.push(line(larp_core::i18n::text(key), "-", Tone::Dim));
                }
            }
            // Active limiter classification, process CPU / prep time, and card load.
            let [made, loaded, making, waiting] = crate::pipeline::host_counts();
            let [busy, copied, prep_ms] =
                [&BUSY, &COPIED, &PREP_MS].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
            let vram = crate::host::host().and_then(|h| h.video_memory_groups());
            let target = vram.map(|g| crate::cardmem::figures().map_or(g[0][0], |f| f.target()));
            let dyn_stage = crate::cardmem::dynamic_stage();
            let fps = (n > 0 && sum > 0.0).then(|| n as f32 * 1000.0 / sum);
            let (limit_label, limit_tone) = classify_bottleneck(BottleneckInput {
                vram_used: vram.map_or(0, |g| g[0][1]),
                vram_target: target.unwrap_or(0),
                vram_budget: vram.map_or(0, |g| g[0][0]),
                shared_used: vram.map_or(0, |g| g[1][1]),
                dynamic_stage: dyn_stage,
                pipelines_making: making.max(waiting),
                fps,
                cap_fps: crate::frame::cap_fps(),
                gpu_busy: busy,
            });
            rows.push(line("Limit", limit_label, limit_tone));
            if let Some(cpu_text) = format_cpu_value(self.cpu.sample(now), prep_ms) {
                rows.push(line("CPU", cpu_text, Tone::Value));
            }
            if busy.is_finite() {
                rows.push(line("GPU", format!("{busy:.0}%  {copied:.0} MB/frame"), Tone::Value));
            }
            // Memory: the process's private memory in the PC's physical
            // memory (`crate::host::private_resident`) and committed bytes
            // (`crate::host::private_bytes`); the card's own memory in
            // use, the target the layer aims to stay under
            // (`crate::cardmem`) and the budget, then that memory by the
            // layer's pools ([`memory`]); and the PC's memory shared with
            // the card once it is used.
            rows.push(line(
                "RAM",
                format_ram_value(crate::host::private_resident(), crate::host::private_bytes()),
                Tone::Value,
            ));
            if let (Some(g), Some(target)) = (vram, target) {
                let over = |group: [u64; 4]| if group[1] > group[0] { Tone::Fixed } else { Tone::Value };
                rows.push(line("VRAM", format!("{:.1} / {:.1} / {:.1} GB", gb(g[0][1]), gb(target), gb(g[0][0])), over(g[0])));
                memory(&mut rows, g[0][0], g[0][1]);
                if g[1][1] >= 1 << 29 {
                    rows.push(line(
                        larp_core::i18n::text("perf.shared"),
                        format!("{:.1} / {:.1} GB", gb(g[1][1]), gb(g[1][0])),
                        over(g[1]),
                    ));
                }
            }
            append_stream_row_with_stage(&mut rows, crate::pager::effective_budget(), dyn_stage);
            // Host pipelines made and loaded so far; and, while any is being
            // made, those being made now and those queued behind them (the
            // queue's count holds both).
            rows.push(line(larp_core::i18n::text("perf.pipelines"), format!("{}", made + loaded), Tone::Value));
            if waiting > 0 {
                let queued = waiting.saturating_sub(making);
                rows.push(line(
                    larp_core::i18n::text("perf.compiling"),
                    larp_core::i18n::format("perf.compiling_detail", &[&making, &queued]),
                    Tone::Fixed,
                ));
            }
            if let Some(label) = super::BUILD_LABEL.get() {
                rows.push(Row {
                    band: Band::Plain,
                    spans: vec![span(0, label, Tone::Dim)],
                });
            }
            Panel { columns: COLUMNS, rows }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::pager::{BudgetSource, format_stream_budget};

        #[test]
        fn stream_budget_row_formats_sources_and_fits_panel_columns() {
            assert_eq!(format_stream_budget(1536 << 20, BudgetSource::Auto), "1.5 GB (auto)");
            assert_eq!(format_stream_budget(768 << 20, BudgetSource::Auto), "768 MB (auto)");
            assert_eq!(format_stream_budget(2500 << 20, BudgetSource::Set), "2.4 GB (set)");
            assert_eq!(format_stream_budget(5 << 30, BudgetSource::Title), "5.0 GB (title)");
            assert_eq!(format_stream_budget(800 << 20, BudgetSource::Title), "800 MB (title)");

            let mut rows = Vec::new();
            append_stream_row_with_stage(&mut rows, None, 0);
            assert!(rows.is_empty());

            for sample in [
                (1536 << 20, BudgetSource::Auto),
                (2500 << 20, BudgetSource::Set),
                (12 << 30, BudgetSource::Title),
            ] {
                rows.clear();
                append_stream_row_with_stage(&mut rows, Some(sample), 0);
                assert_eq!(rows.len(), 1);
                let spans = &rows[0].spans;
                assert_eq!(spans.len(), 2);
                assert_eq!(spans[0].column, 0);
                assert_eq!(spans[0].text, "Stream");
                assert!(spans[1].column > spans[0].text.len() as u16);
                assert_eq!(spans[1].column as usize + spans[1].text.len(), COLUMNS as usize);
            }

            // 4-stage Dynamic VRAM indicator keeps right-alignment crisp with >= 1 space gap from `"Stream"`.
            for (sample, stage, expected) in [
                (Some((1536 << 20, BudgetSource::Auto)), 1, "1.5 GB (auto) [2K]"),
                (Some((2500 << 20, BudgetSource::Set)), 2, "2.4 GB (set) [1K]"),
                (Some((5 << 30, BudgetSource::Title)), 3, "5.0 GB (title) [1K-1]"),
                (Some((12 << 30, BudgetSource::Title)), 4, "12.0 GB (title) [512-2]"),
                (None, 1, "[2K]"),
                (None, 4, "[512-2]"),
            ] {
                rows.clear();
                append_stream_row_with_stage(&mut rows, sample, stage);
                assert_eq!(rows.len(), 1);
                let spans = &rows[0].spans;
                assert_eq!(spans.len(), 2);
                assert_eq!(spans[0].column, 0);
                assert_eq!(spans[0].text, "Stream");
                assert_eq!(spans[1].text, expected);
                assert!(spans[1].column > spans[0].text.len() as u16);
                assert_eq!(spans[1].column as usize + spans[1].text.len(), COLUMNS as usize);
            }
        }

        #[test]
        fn classify_bottleneck_prioritizes_vram_shaders_cap_and_compute_balance() {
            const GB: u64 = 1 << 30;
            let base = BottleneckInput {
                vram_used: 6 * GB,
                vram_target: 7 * GB,
                vram_budget: 8 * GB,
                shared_used: 0,
                dynamic_stage: 0,
                pipelines_making: 0,
                fps: Some(45.0),
                cap_fps: Some(60.0),
                gpu_busy: 95.0,
            };

            // Priority 1: VRAM wall (over budget, high governor stage over target, or >=2 GiB shared spill at target).
            let over_budget = BottleneckInput {
                vram_used: 8 * GB + 1,
                pipelines_making: 3,
                fps: Some(60.0),
                ..base
            };
            assert_eq!(classify_bottleneck(over_budget).0, "VRAM!");

            let stage3_over_target = BottleneckInput {
                vram_used: 7 * GB + 1,
                dynamic_stage: 3,
                pipelines_making: 2,
                ..base
            };
            assert_eq!(classify_bottleneck(stage3_over_target).0, "VRAM!");

            let stage2_over_target = BottleneckInput {
                vram_used: 7 * GB + 1,
                dynamic_stage: 2,
                ..base
            };
            assert_eq!(classify_bottleneck(stage2_over_target).0, "GPU");

            let shared_spill = BottleneckInput {
                vram_used: 7 * GB,
                shared_used: 2 * GB,
                pipelines_making: 1,
                ..base
            };
            assert_eq!(classify_bottleneck(shared_spill).0, "VRAM!");

            // Shared >= 2 GiB below target does not misclassify as VRAM wall.
            let shared_under_target = BottleneckInput {
                vram_used: 7 * GB - 1,
                shared_used: 2 * GB,
                ..base
            };
            assert_eq!(classify_bottleneck(shared_under_target).0, "GPU");

            // Priority 2: Shaders compiling beats FPS cap, GPU, and CPU.
            let shaders = BottleneckInput {
                pipelines_making: 4,
                fps: Some(60.0),
                gpu_busy: 50.0,
                ..base
            };
            assert_eq!(classify_bottleneck(shaders), ("Shaders", Tone::Fixed));

            // Priority 3: FPS cap (within 2 fps of cap) beats GPU and CPU.
            let capped = BottleneckInput {
                fps: Some(58.5),
                cap_fps: Some(60.0),
                gpu_busy: 40.0,
                ..base
            };
            assert_eq!(classify_bottleneck(capped), ("FPS cap", Tone::Dim));

            // Priority 4: GPU bound (>= 90%).
            assert_eq!(classify_bottleneck(BottleneckInput { gpu_busy: 90.0, ..base }), ("GPU", Tone::Now));

            // Priority 5: CPU bound (< 85%).
            assert_eq!(classify_bottleneck(BottleneckInput { gpu_busy: 84.9, ..base }), ("CPU", Tone::Value));

            // Priority 6: Balanced (85%..90%).
            assert_eq!(classify_bottleneck(BottleneckInput { gpu_busy: 85.0, ..base }), ("GPU/CPU", Tone::Text));
            assert_eq!(classify_bottleneck(BottleneckInput { gpu_busy: 89.9, ..base }), ("GPU/CPU", Tone::Text));

            // Priority 7: Warming up before first-second GPU figures arrive.
            let warmup = BottleneckInput {
                gpu_busy: f32::NAN,
                ..base
            };
            assert_eq!(classify_bottleneck(warmup), ("--", Tone::Dim));

            // Verify every Limit label fits cleanly with right-alignment in COLUMNS.
            for label in ["VRAM!", "Shaders", "FPS cap", "GPU", "CPU", "GPU/CPU", "--"] {
                let row = line("Limit", label, Tone::Dim);
                assert!(row.spans[1].column > row.spans[0].text.len() as u16);
                assert_eq!(row.spans[1].column as usize + row.spans[1].text.len(), COLUMNS as usize);
            }
        }

        #[test]
        fn cpu_and_ram_rows_format_and_fit_panel_columns() {
            // CPU percent math and clamping.
            assert_eq!(cpu_percent(40_000_000, Duration::from_secs(1), 8), Some(50.0));
            assert_eq!(cpu_percent(100_000_000, Duration::from_secs(1), 4), Some(100.0));
            assert_eq!(cpu_percent(10_000_000, Duration::ZERO, 8), None);
            assert_eq!(cpu_percent(10_000_000, Duration::from_secs(1), 0), None);

            // CPU row formatting with and without process CPU %.
            assert_eq!(format_cpu_value(Some(42.4), 6.42), Some("42%  6.4 ms/frame".to_owned()));
            assert_eq!(format_cpu_value(None, 6.42), Some("6.4 ms/frame".to_owned()));
            assert_eq!(format_cpu_value(Some(18.2), f32::NAN), Some("18%".to_owned()));
            assert_eq!(format_cpu_value(None, f32::NAN), None);

            for cpu_val in [
                format_cpu_value(Some(42.0), 6.4).unwrap(),
                format_cpu_value(Some(100.0), 999.9).unwrap(),
                format_cpu_value(None, 12.3).unwrap(),
            ] {
                let row = line("CPU", cpu_val, Tone::Value);
                assert!(row.spans[1].column > row.spans[0].text.len() as u16);
                assert_eq!(row.spans[1].column as usize + row.spans[1].text.len(), COLUMNS as usize);
            }

            // RAM row formatting with commit bytes and fallback without commit.
            let typical = format_ram_value((9.4 * (1u64 << 30) as f64) as u64, (18.2 * (1u64 << 30) as f64) as u64);
            assert_eq!(typical, "9.4 GB (18.2 cmt)");
            assert_eq!(format_ram_value(4 << 30, 0), "4.0 GB");

            for ram_val in [
                typical,
                format_ram_value(512 << 20, 1536 << 20),
                format_ram_value(128 << 30, 256 << 30),
            ] {
                let row = line("RAM", ram_val, Tone::Value);
                assert!(row.spans[1].column > row.spans[0].text.len() as u16);
                assert_eq!(row.spans[1].column as usize + row.spans[1].text.len(), COLUMNS as usize);
            }
        }

        #[test]
        fn mode_parsing_and_three_state_cycle_and_mini_row_fit() {
            assert_eq!(Mode::parse(""), Mode::Off);
            assert_eq!(Mode::parse("0"), Mode::Off);
            assert_eq!(Mode::parse("off"), Mode::Off);
            assert_eq!(Mode::parse("1"), Mode::Full);
            assert_eq!(Mode::parse("full"), Mode::Full);
            assert_eq!(Mode::parse("mini"), Mode::Mini);
            assert_eq!(Mode::parse("small"), Mode::Mini);
            assert_eq!(Mode::parse("compact"), Mode::Mini);
            assert_eq!(Mode::parse("2"), Mode::Mini);

            assert_eq!(Mode::Off.next_cycle(), Mode::Full);
            assert_eq!(Mode::Full.next_cycle(), Mode::Mini);
            assert_eq!(Mode::Mini.next_cycle(), Mode::Off);

            const GB: u64 = 1 << 30;
            let row = format_mini_memory_row(Some([8 * GB, 6 * GB, 0, 0]), 12 * GB);
            assert_eq!(row.spans.len(), 2);
            assert_eq!(row.spans[0].text, "VRAM 6.0/8.0G");
            assert_eq!(row.spans[1].text, "RAM 12.0G");
            assert!(row.spans[1].column > row.spans[0].text.len() as u16);
            assert_eq!(row.spans[1].column as usize + row.spans[1].text.len(), COLUMNS as usize);
        }

        #[test]
        fn shown_fg_fps_covers_streamline_xess_and_dlssfg() {
            // FG off: nothing shown.
            assert_eq!(compute_shown_fg_fps(30.0, None, 1, 0), None);
            // Streamline DLSS-G 2x / 3x / 4x multiplies title present rate.
            assert_eq!(compute_shown_fg_fps(30.0, None, 2, 0), Some(60.0));
            assert_eq!(compute_shown_fg_fps(30.0, None, 4, 0), Some(120.0));
            // XeSS FG 2x multiplies title present rate; shown_each <= 1 ignored.
            assert_eq!(compute_shown_fg_fps(28.0, Some(2), 1, 0), Some(56.0));
            assert_eq!(compute_shown_fg_fps(28.0, Some(1), 1, 0), None);
            // MFG Unlocker / FSR FG presents every shown frame directly.
            assert_eq!(compute_shown_fg_fps(60.0, None, 1, 1), Some(60.0));
        }
    }
}
