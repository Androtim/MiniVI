//! Full-resolution native backbuffer screenshots on `F12` (`VK_F12`).
//!
//! Enabled by default (`VICTORY_SCREENSHOTS=0` disables it). When `F12` is
//! pressed while one of our windows has focus, the active swapchain backbuffer
//! is copied after the `F3` overlay and menu draw, read back once its GPU fence
//! completes, converted to 8-bit RGB PNG on a background worker thread, and
//! written to `<VICTORY_HOME>\screenshots\minivi-YYYYMMDD-HHMMSS.png` or
//! `%LOCALAPPDATA%\victory\screenshots\minivi-YYYYMMDD-HHMMSS.png`.

use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};
use windows_sys::Win32::Foundation::SYSTEMTIME;
use windows_sys::Win32::System::SystemInformation::GetLocalTime;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F12};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::{Host, HostList, transition};

/// Maximum queued readback buffers awaiting background PNG encoding.
const MAX_IN_FLIGHT: usize = 4;

static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static KEY_STATE: Mutex<EdgeTrigger> = Mutex::new(EdgeTrigger::new());

/// Rising-edge key state machine so holding `F12` triggers only once per press.
#[derive(Default)]
struct EdgeTrigger {
    was_down: bool,
    pending: bool,
}

impl EdgeTrigger {
    const fn new() -> Self {
        Self { was_down: false, pending: false }
    }

    /// Updates key state; sets `pending` only on a `false -> true` transition.
    fn update(&mut self, down: bool) -> bool {
        let triggered = down && !self.was_down;
        self.was_down = down;
        if triggered {
            self.pending = true;
        }
        triggered
    }

    /// Consumes any latched rising-edge trigger.
    fn take_pending(&mut self) -> bool {
        std::mem::take(&mut self.pending)
    }
}

fn is_enabled_value(value: Option<&OsStr>) -> bool {
    value.is_none_or(|v| v.to_string_lossy().trim() != "0")
}

/// Whether `F12` screenshots are enabled (`VICTORY_SCREENSHOTS=0` disables).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| is_enabled_value(std::env::var_os("VICTORY_SCREENSHOTS").as_deref()))
}

fn is_our_window_foreground() -> bool {
    let mut process = 0;
    // SAFETY: `GetForegroundWindow` and `GetWindowThreadProcessId` take a valid out pointer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

fn poll_key_once() {
    if !enabled() {
        return;
    }
    // SAFETY: plain Win32 query; sign bit indicates key currently held down.
    let down = is_our_window_foreground() && unsafe { GetAsyncKeyState(i32::from(VK_F12)) } < 0;
    KEY_STATE.lock().unwrap_or_else(|e| e.into_inner()).update(down);
}

/// Starts the background `F12` key-polling thread (if screenshots are enabled)
/// so short taps between frames are never missed.
pub(super) fn init() {
    if !enabled() {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory-screenshot-keys".into())
            .spawn(|| loop {
                std::thread::sleep(Duration::from_millis(10));
                poll_key_once();
            });
    });
}

/// Parses comma-separated screenshot delay thresholds in seconds (`VICTORY_SCREENSHOT_AT_S`).
fn parse_schedule(value: Option<&OsStr>) -> Vec<u64> {
    let Some(value) = value else {
        return Vec::new();
    };
    let mut times: Vec<u64> = value
        .to_string_lossy()
        .split([',', ';', ' '])
        .filter_map(|part| part.trim().parse::<u64>().ok().filter(|&s| s > 0))
        .collect();
    times.sort_unstable();
    times.dedup();
    times
}

struct Schedule {
    started: Instant,
    slots: Vec<(u64, AtomicBool)>,
}

impl Schedule {
    fn from_value(value: Option<&OsStr>, started: Instant) -> Option<Self> {
        let times = parse_schedule(value);
        if times.is_empty() {
            return None;
        }
        Some(Self {
            started,
            slots: times.into_iter().map(|s| (s, AtomicBool::new(false))).collect(),
        })
    }

    fn take_due(&self, now: Instant) -> bool {
        let elapsed = now.saturating_duration_since(self.started).as_secs();
        let mut due = false;
        for (sec, fired) in &self.slots {
            if elapsed >= *sec && !fired.swap(true, Ordering::Relaxed) {
                due = true;
            }
        }
        due
    }
}

fn schedule() -> Option<&'static Schedule> {
    static SCHEDULE: OnceLock<Option<Schedule>> = OnceLock::new();
    SCHEDULE
        .get_or_init(|| Schedule::from_value(std::env::var_os("VICTORY_SCREENSHOT_AT_S").as_deref(), Instant::now()))
        .as_ref()
}

/// Polls `F12` once more on the present path (and checks any opt-in
/// `VICTORY_SCREENSHOT_AT_S` schedule) and consumes any pending trigger.
fn take_request() -> bool {
    if !enabled() {
        return false;
    }
    poll_key_once();
    let scheduled = schedule().is_some_and(|s| s.take_due(Instant::now()));
    let keyed = KEY_STATE.lock().unwrap_or_else(|e| e.into_inner()).take_pending();
    scheduled || keyed
}

/// A backbuffer copy recorded onto a command list, ready for readback after submission.
pub(super) struct Pending {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    width: u32,
    height: u32,
}

// SAFETY: `ID3D12Resource` is free-threaded and `Pending` is moved exclusively to the worker.
unsafe impl Send for Pending {}

impl Drop for Pending {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Local calendar timestamp for screenshot filenames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Timestamp {
    pub year: u16,
    pub month: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
}

impl Timestamp {
    fn now_local() -> Self {
        // SAFETY: `SYSTEMTIME` is plain POD filled by `GetLocalTime`.
        let st = unsafe {
            let mut st = std::mem::zeroed::<SYSTEMTIME>();
            GetLocalTime(&mut st);
            st
        };
        Self {
            year: st.wYear,
            month: st.wMonth,
            day: st.wDay,
            hour: st.wHour,
            minute: st.wMinute,
            second: st.wSecond,
        }
    }
}

/// If `F12` triggered a screenshot, records a `CopyTextureRegion` of the active
/// `back` buffer (currently in `D3D12_RESOURCE_STATE_COPY_DEST`) into a staging
/// readback buffer and leaves `back` in `D3D12_RESOURCE_STATE_COPY_SOURCE`.
pub(super) fn record(host: &Host, copy: &HostList, back: &ID3D12Resource) -> Option<Pending> {
    if !take_request() {
        return None;
    }
    if IN_FLIGHT.load(Ordering::Relaxed) >= MAX_IN_FLIGHT {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!("screenshot skipped: background encoder queue is full");
        }
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let _ours = crate::replay::record::unrecorded();

    // SAFETY: `back` is a live swapchain backbuffer.
    let desc = unsafe { back.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
        || bytes_per_pixel(desc.Format).is_none()
    {
        tracing::warn!(
            format = desc.Format.0,
            width = desc.Width,
            height = desc.Height,
            "screenshot skipped: unsupported backbuffer format or dimensions"
        );
        return None;
    }

    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0u64;
    // SAFETY: valid texture descriptor; outputs describe subresource 0.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    if total == 0 {
        return None;
    }

    let buffer = host.read_back_buffer(total)?;
    copy.keep(&buffer);
    IN_FLIGHT.fetch_add(1, Ordering::Relaxed);

    // SAFETY: `copy.list` is open, `back` is in `COPY_DEST`, and `buffer` has `total` bytes in `COPY_DEST`.
    unsafe {
        copy.list.ResourceBarrier(&[transition(
            back,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(back),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        copy.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }

    Some(Pending {
        buffer,
        footprint,
        width: desc.Width as u32,
        height: desc.Height,
    })
}

struct Job {
    pending: Pending,
    fence: Option<(ID3D12Fence, u64)>,
    timestamp: Timestamp,
}

// SAFETY: `ID3D12Fence` is free-threaded; ownership transfers to the worker thread.
unsafe impl Send for Job {}

/// Hands a submitted backbuffer copy off to the background PNG writer thread.
/// When `fence` is `Some((fence, value))`, the worker waits on `fence` before
/// mapping the readback buffer so the presenting thread never stalls.
pub(super) fn submit(pending: Pending, fence: Option<(ID3D12Fence, u64)>) {
    static WORKER: OnceLock<Option<mpsc::Sender<Job>>> = OnceLock::new();
    let Some(tx) = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-screenshot".into())
            .spawn(move || worker_loop(&rx))
            .ok()
            .map(|_| tx)
    }) else {
        tracing::warn!("screenshot not saved: could not start background writer thread");
        return;
    };
    let job = Job {
        pending,
        fence,
        timestamp: Timestamp::now_local(),
    };
    if tx.send(job).is_err() {
        tracing::warn!("screenshot not saved: background writer thread stopped");
    }
}

struct EventHandle(HANDLE);

impl EventHandle {
    fn new() -> Option<Self> {
        // SAFETY: creates an unnamed auto-reset Win32 event.
        unsafe { CreateEventW(None, false, false, None) }.ok().map(Self)
    }
}

impl Drop for EventHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: handle owned exclusively by this wrapper.
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

const FENCE_WAIT_TIMEOUT: Duration = Duration::from_secs(30);
const FENCE_WAIT_SLICE: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitOutcome {
    Signaled,
    TimedOut,
    Failed(u32),
}

trait FenceWaitOps {
    fn completed(&self) -> u64;
    fn reset_event(&self);
    fn set_event_on_completion(&self, target: u64) -> Result<(), String>;
    fn wait_event(&self, timeout_ms: u32) -> WaitOutcome;
}

struct D3d12FenceWait<'a> {
    fence: &'a ID3D12Fence,
    event: Option<&'a EventHandle>,
}

impl FenceWaitOps for D3d12FenceWait<'_> {
    fn completed(&self) -> u64 {
        // SAFETY: `GetCompletedValue` is thread-safe on `ID3D12Fence`.
        unsafe { self.fence.GetCompletedValue() }
    }

    fn reset_event(&self) {
        if let Some(event) = self.event {
            // SAFETY: `event.0` is a valid Win32 event handle owned by the worker.
            unsafe {
                let _ = ResetEvent(event.0);
            }
        }
    }

    fn set_event_on_completion(&self, target: u64) -> Result<(), String> {
        let Some(event) = self.event else {
            return Ok(());
        };
        // SAFETY: `SetEventOnCompletion` is thread-safe on `ID3D12Fence` and `event.0` outlives the wait.
        unsafe { self.fence.SetEventOnCompletion(target, event.0) }.map_err(|e| e.to_string())
    }

    fn wait_event(&self, timeout_ms: u32) -> WaitOutcome {
        let Some(event) = self.event else {
            return WaitOutcome::TimedOut;
        };
        // SAFETY: `event.0` is a valid Win32 event handle.
        match unsafe { WaitForSingleObject(event.0, timeout_ms) } {
            WAIT_OBJECT_0 => WaitOutcome::Signaled,
            WAIT_TIMEOUT => WaitOutcome::TimedOut,
            other => WaitOutcome::Failed(other.0),
        }
    }
}

fn wait_for_fence_with(
    ops: &impl FenceWaitOps,
    target: u64,
    has_event: bool,
    timeout: Duration,
    slice: Duration,
) -> bool {
    if target == 0 {
        return true;
    }
    let completed = ops.completed();
    if completed == u64::MAX {
        tracing::warn!("screenshot aborted: GPU device removed");
        return false;
    }
    if completed >= target {
        return true;
    }

    let deadline = Instant::now() + timeout;
    if !has_event {
        loop {
            let now = ops.completed();
            if now == u64::MAX {
                tracing::warn!("screenshot aborted: GPU device removed");
                return false;
            }
            if now >= target {
                return true;
            }
            if Instant::now() >= deadline {
                tracing::warn!(target, "screenshot timed out waiting for GPU fence");
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // Clear any leftover signal from an earlier timed-out job, then arm `target`
    // and loop until `completed() >= target` so a late stale wakeup on the reused
    // auto-reset event cannot trick us into mapping an unfinished readback buffer.
    ops.reset_event();
    if let Err(err) = ops.set_event_on_completion(target) {
        tracing::warn!(error = %err, "screenshot wait failed on SetEventOnCompletion");
        return false;
    }

    loop {
        let now = ops.completed();
        if now == u64::MAX {
            tracing::warn!("screenshot aborted: GPU device removed while waiting");
            return false;
        }
        if now >= target {
            return true;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            tracing::warn!(target, "screenshot timed out waiting for GPU fence");
            return false;
        }
        let slice_ms = remaining.min(slice).as_millis().clamp(1, u128::from(u32::MAX)) as u32;
        match ops.wait_event(slice_ms) {
            WaitOutcome::Signaled | WaitOutcome::TimedOut => {}
            WaitOutcome::Failed(status) => {
                tracing::warn!(status, "screenshot wait failed");
                return false;
            }
        }
    }
}

fn wait_for_fence(fence: &ID3D12Fence, target: u64, event: Option<&EventHandle>) -> bool {
    let ops = D3d12FenceWait { fence, event };
    wait_for_fence_with(&ops, target, event.is_some(), FENCE_WAIT_TIMEOUT, FENCE_WAIT_SLICE)
}

fn worker_loop(rx: &mpsc::Receiver<Job>) {
    let event = EventHandle::new();
    while let Ok(job) = rx.recv() {
        process_job(job, event.as_ref());
    }
}

fn process_job(job: Job, event: Option<&EventHandle>) {
    let Job { pending, fence, timestamp } = job;
    if let Some((ref fence, value)) = fence
        && !wait_for_fence(fence, value, event)
    {
        return;
    }

    let fp = pending.footprint.Footprint;
    let width = pending.width;
    let height = pending.height;
    let Some(bpp) = bytes_per_pixel(fp.Format) else {
        tracing::warn!(format = fp.Format.0, "screenshot not saved: unsupported format");
        return;
    };
    let pitch = fp.RowPitch as usize;
    let Some(needed) = (height as usize)
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(pitch))
        .and_then(|bytes| bytes.checked_add(width as usize * bpp))
    else {
        return;
    };

    let mut ptr = std::ptr::null_mut();
    let rgb = {
        // SAFETY: the GPU fence has completed; we read only within the placed footprint bounds
        // and specify a zero write range on unmap.
        unsafe {
            if let Err(err) = pending.buffer.Map(0, None, Some(&mut ptr)) {
                tracing::warn!(error = %err, "screenshot map failed");
                return;
            }
            let src = ptr.cast::<u8>().add(pending.footprint.Offset as usize);
            let rows = std::slice::from_raw_parts(src, needed);
            let rgb = to_rgb8(fp.Format, width, height, pitch, rows);
            pending.buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            rgb
        }
    };
    // Release the staging buffer before PNG compression and disk I/O.
    drop(pending);

    let Some(rgb) = rgb else {
        tracing::warn!(format = fp.Format.0, "screenshot conversion failed");
        return;
    };
    let Some(png) = encode_png_rgb8(width, height, &rgb) else {
        tracing::warn!(width, height, "screenshot PNG compression failed");
        return;
    };
    let Some(dir) = screenshots_dir() else {
        tracing::warn!("screenshot not saved: neither VICTORY_HOME nor LOCALAPPDATA is set");
        return;
    };

    match write_unique_png(&dir, timestamp, &png) {
        Ok(path) => {
            let filename = path.file_name().and_then(|n| n.to_str()).unwrap_or("screenshot.png");
            tracing::info!(
                file = filename,
                dimensions = format_args!("{width}x{height}"),
                path = %path.display(),
                "screenshot saved"
            );
        }
        Err(err) => {
            tracing::warn!(error = %err, dir = %dir.display(), "screenshot could not be written");
        }
    }
}

/// Resolves the screenshot directory (`<VICTORY_HOME>\screenshots` or
/// `%LOCALAPPDATA%\victory\screenshots`).
pub(super) fn screenshots_dir() -> Option<PathBuf> {
    screenshots_dir_from(|k| std::env::var_os(k))
}

pub(super) fn screenshots_dir_from(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    let non_empty = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(home) = non_empty("VICTORY_HOME") {
        return Some(home.join("screenshots"));
    }
    non_empty("LOCALAPPDATA").map(|base| base.join("victory").join("screenshots"))
}

pub(super) fn format_filename(ts: Timestamp, suffix: u32) -> String {
    if suffix == 0 {
        format!(
            "minivi-{:04}{:02}{:02}-{:02}{:02}{:02}.png",
            ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second
        )
    } else {
        format!(
            "minivi-{:04}{:02}{:02}-{:02}{:02}{:02}-{suffix}.png",
            ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second
        )
    }
}

fn write_unique_png(dir: &Path, ts: Timestamp, png: &[u8]) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    for suffix in 0..1000u32 {
        let path = dir.join(format_filename(ts, suffix));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                if let Err(err) = file.write_all(png) {
                    drop(file);
                    let _ = std::fs::remove_file(&path);
                    return Err(err);
                }
                return Ok(path);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "too many screenshots within the same second",
    ))
}

fn bytes_per_pixel(format: DXGI_FORMAT) -> Option<usize> {
    match format.0 {
        // RGBA8 / BGRA8 / BGRX8 / R10G10B10A2
        23..=25 | 27..=32 | 87..=88 | 90..=93 => Some(4),
        // R16G16B16A16_FLOAT / TYPELESS
        9..=10 => Some(8),
        _ => None,
    }
}

/// Converts a swapchain backbuffer readback slice into tightly-packed 8-bit RGB.
pub(super) fn to_rgb8(
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    pitch: usize,
    rows: &[u8],
) -> Option<Vec<u8>> {
    let bpp = bytes_per_pixel(format)?;
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let row_bytes = w.checked_mul(bpp)?;
    let required = (h - 1).checked_mul(pitch)?.checked_add(row_bytes)?;
    if pitch < row_bytes || rows.len() < required {
        return None;
    }

    let mut out = Vec::with_capacity(w.checked_mul(h)?.checked_mul(3)?);
    match format.0 {
        // RGBA8 (UNORM / UNORM_SRGB / TYPELESS)
        27..=32 => {
            for y in 0..h {
                let row = &rows[y * pitch..y * pitch + row_bytes];
                for px in row.chunks_exact(4) {
                    out.extend_from_slice(&px[..3]);
                }
            }
        }
        // BGRA8 / BGRX8 (UNORM / UNORM_SRGB / TYPELESS)
        87..=88 | 90..=93 => {
            for y in 0..h {
                let row = &rows[y * pitch..y * pitch + row_bytes];
                for px in row.chunks_exact(4) {
                    out.extend_from_slice(&[px[2], px[1], px[0]]);
                }
            }
        }
        // R10G10B10A2 (UNORM / TYPELESS)
        23..=25 => {
            let scale10 = |c: u32| ((c * 255 + 511) / 1023) as u8;
            for y in 0..h {
                let row = &rows[y * pitch..y * pitch + row_bytes];
                for px in row.chunks_exact(4) {
                    let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    out.push(scale10(v & 0x3ff));
                    out.push(scale10((v >> 10) & 0x3ff));
                    out.push(scale10((v >> 20) & 0x3ff));
                }
            }
        }
        // R16G16B16A16_FLOAT (scRGB linear -> clamped SDR sRGB)
        9..=10 => {
            for y in 0..h {
                let row = &rows[y * pitch..y * pitch + row_bytes];
                for px in row.chunks_exact(8) {
                    let r = half_to_f32(u16::from_le_bytes([px[0], px[1]]));
                    let g = half_to_f32(u16::from_le_bytes([px[2], px[3]]));
                    let b = half_to_f32(u16::from_le_bytes([px[4], px[5]]));
                    out.push(linear_to_srgb_u8(r));
                    out.push(linear_to_srgb_u8(g));
                    out.push(linear_to_srgb_u8(b));
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

fn half_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) != 0;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    let mag = match exp {
        0 => man * 2f32.powi(-24),
        31 => {
            if man != 0.0 {
                return f32::NAN;
            }
            f32::INFINITY
        }
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign { -mag } else { mag }
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let clamped = if v.is_nan() || v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    };
    let srgb = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Encodes tightly-packed 8-bit RGB pixels (`width * height * 3` bytes) as a PNG.
pub(super) fn encode_png_rgb8(width: u32, height: u32, rgb: &[u8]) -> Option<Vec<u8>> {
    let row = (width as usize).checked_mul(3)?;
    let expected = row.checked_mul(height as usize)?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return None;
    }

    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgb.chunks_exact(row) {
        raw.push(0); // filter type 0 (None)
        raw.extend_from_slice(line);
    }

    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
    if rc != zlib_rs::ReturnCode::Ok {
        return None;
    }

    let mut png = Vec::with_capacity(64 + idat.len());
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8..13].copy_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    append_chunk(&mut png, b"IHDR", &ihdr);
    append_chunk(&mut png, b"IDAT", idat);
    append_chunk(&mut png, b"IEND", &[]);
    Some(png)
}

fn append_chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend_from_slice(kind);
    png.extend_from_slice(data);
    let crc = crc32(&png[start..]);
    png.extend_from_slice(&crc.to_be_bytes());
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;

    fn decode_png_rgb8(png: &[u8]) -> (u32, u32, Vec<u8>) {
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut pos = 8;
        let mut width = 0;
        let mut height = 0;
        let mut idat = Vec::new();
        let mut saw_iend = false;

        while pos < png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let kind: &[u8; 4] = png[pos + 4..pos + 8].try_into().unwrap();
            let data = &png[pos + 8..pos + 8 + len];
            let crc = u32::from_be_bytes(png[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            assert_eq!(crc32(&png[pos + 4..pos + 8 + len]), crc);
            match kind {
                b"IHDR" => {
                    assert_eq!(len, 13);
                    width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                    height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                    assert_eq!(&data[8..13], &[8, 2, 0, 0, 0]);
                }
                b"IDAT" => idat.extend_from_slice(data),
                b"IEND" => {
                    assert_eq!(len, 0);
                    saw_iend = true;
                }
                _ => {}
            }
            pos += 12 + len;
        }
        assert!(saw_iend);
        let row_bytes = width as usize * 3;
        let mut raw = vec![0u8; (row_bytes + 1) * height as usize];
        let (out, rc) =
            zlib_rs::decompress_slice(&mut raw, &idat, zlib_rs::InflateConfig::default());
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let mut rgb = Vec::with_capacity(row_bytes * height as usize);
        for scanline in out.chunks_exact(row_bytes + 1) {
            assert_eq!(scanline[0], 0);
            rgb.extend_from_slice(&scanline[1..]);
        }
        (width, height, rgb)
    }

    #[test]
    fn env_switch_is_on_by_default_and_zero_disables() {
        assert!(is_enabled_value(None));
        assert!(is_enabled_value(Some(OsStr::new("1"))));
        assert!(is_enabled_value(Some(OsStr::new("true"))));
        assert!(!is_enabled_value(Some(OsStr::new("0"))));
        assert!(!is_enabled_value(Some(OsStr::new(" 0 "))));
    }

    #[test]
    fn edge_trigger_debounces_held_key_and_fires_once_per_press() {
        let mut trig = EdgeTrigger::new();
        assert!(!trig.update(false));
        assert!(!trig.take_pending());

        // Initial press triggers once; holding stays silent.
        assert!(trig.update(true));
        assert!(!trig.update(true));
        assert!(!trig.update(true));
        assert!(trig.take_pending());
        assert!(!trig.take_pending());

        // Continued hold does not re-trigger.
        assert!(!trig.update(true));
        assert!(!trig.take_pending());

        // Release then press again triggers cleanly.
        assert!(!trig.update(false));
        assert!(!trig.take_pending());
        assert!(trig.update(true));
        assert!(trig.take_pending());
    }

    #[test]
    fn screenshots_dir_prefers_victory_home_over_localappdata() {
        let dir = screenshots_dir_from(|k| match k {
            "VICTORY_HOME" => Some(OsString::from("custom-home")),
            "LOCALAPPDATA" => Some(OsString::from("local-app-data")),
            _ => None,
        });
        assert_eq!(dir, Some(PathBuf::from("custom-home").join("screenshots")));

        let fallback = screenshots_dir_from(|k| match k {
            "VICTORY_HOME" => Some(OsString::new()),
            "LOCALAPPDATA" => Some(OsString::from("local-app-data")),
            _ => None,
        });
        assert_eq!(
            fallback,
            Some(PathBuf::from("local-app-data").join("victory").join("screenshots"))
        );

        assert_eq!(screenshots_dir_from(|_| None), None);
    }

    #[test]
    fn filename_generation_and_same_second_uniqueness() {
        let ts = Timestamp {
            year: 2026,
            month: 12,
            day: 2,
            hour: 9,
            minute: 5,
            second: 7,
        };
        assert_eq!(format_filename(ts, 0), "minivi-20261202-090507.png");
        assert_eq!(format_filename(ts, 2), "minivi-20261202-090507-2.png");

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("screenshots");
        let p1 = write_unique_png(&dir, ts, b"png1").unwrap();
        let p2 = write_unique_png(&dir, ts, b"png2").unwrap();
        assert_eq!(p1.file_name().unwrap(), "minivi-20261202-090507.png");
        assert_eq!(p2.file_name().unwrap(), "minivi-20261202-090507-1.png");
        assert_eq!(std::fs::read(&p1).unwrap(), b"png1");
        assert_eq!(std::fs::read(&p2).unwrap(), b"png2");
    }

    #[test]
    fn bgra8_and_rgba8_convert_to_rgb8_png_respecting_row_pitch() {
        // 2x2 image with 256-byte pitch on row 0 and tightly packed row 1.
        let mut bgra = vec![0xAAu8; 256 + 8];
        // Row 0: (B=10, G=20, R=30, A=255), (B=40, G=50, R=60, A=128)
        bgra[0..8].copy_from_slice(&[10, 20, 30, 255, 40, 50, 60, 128]);
        // Row 1: (B=70, G=80, R=90, A=0), (B=100, G=110, R=120, A=255)
        bgra[256..264].copy_from_slice(&[70, 80, 90, 0, 100, 110, 120, 255]);

        for fmt in [
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_B8G8R8X8_UNORM,
        ] {
            let rgb = to_rgb8(fmt, 2, 2, 256, &bgra).unwrap();
            assert_eq!(rgb, [30, 20, 10, 60, 50, 40, 90, 80, 70, 120, 110, 100]);
            let png = encode_png_rgb8(2, 2, &rgb).unwrap();
            let (w, h, decoded) = decode_png_rgb8(&png);
            assert_eq!((w, h), (2, 2));
            assert_eq!(decoded, rgb);
        }

        for fmt in [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB] {
            let rgb = to_rgb8(fmt, 2, 2, 256, &bgra).unwrap();
            assert_eq!(rgb, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
            let png = encode_png_rgb8(2, 2, &rgb).unwrap();
            let (w, h, decoded) = decode_png_rgb8(&png);
            assert_eq!((w, h), (2, 2));
            assert_eq!(decoded, rgb);
        }
    }

    #[test]
    fn r10g10b10a2_converts_to_rgb8_png() {
        let p0 = (1023u32 | (512u32 << 10) | (3u32 << 30)).to_le_bytes();
        let p1 = (511u32 | (1023u32 << 20) | (1u32 << 30)).to_le_bytes();
        let mut rows = [0u8; 8];
        rows[0..4].copy_from_slice(&p0);
        rows[4..8].copy_from_slice(&p1);

        let rgb = to_rgb8(DXGI_FORMAT_R10G10B10A2_UNORM, 2, 1, 8, &rows).unwrap();
        assert_eq!(rgb, [255, 128, 0, 127, 0, 255]);
        let png = encode_png_rgb8(2, 1, &rgb).unwrap();
        let (w, h, decoded) = decode_png_rgb8(&png);
        assert_eq!((w, h), (2, 1));
        assert_eq!(decoded, rgb);
    }

    #[test]
    fn r16g16b16a16_float_converts_to_srgb_rgb8_png() {
        // Half-floats: 1.0 (0x3C00), 0.214 (~sRGB 0.5 -> 0x32DE?), 0.0 (0x0000), -0.5 (0xB800)
        // Also 2.0 (0x4000) clamps cleanly to 255, NaN (0x7E00) becomes 0.
        let mut rows = Vec::new();
        for h in [0x3C00u16, 0x32DE, 0x0000, 0x3C00, 0x4000, 0xB800, 0x7E00, 0x3C00] {
            rows.extend_from_slice(&h.to_le_bytes());
        }
        let rgb = to_rgb8(DXGI_FORMAT_R16G16B16A16_FLOAT, 2, 1, 16, &rows).unwrap();
        assert_eq!(rgb[0], 255);
        assert!((rgb[1] as i16 - 127).abs() <= 1, "got {}", rgb[1]);
        assert_eq!(rgb[2], 0);
        assert_eq!(&rgb[3..6], &[255, 0, 0]);
        let png = encode_png_rgb8(2, 1, &rgb).unwrap();
        let (w, h, decoded) = decode_png_rgb8(&png);
        assert_eq!((w, h), (2, 1));
        assert_eq!(decoded, rgb);
    }

    #[test]
    fn crc_matches_png_iend_check_value() {
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
    }

    struct FakeFence {
        completed: std::sync::atomic::AtomicU64,
        waiters: Mutex<Vec<(u64, usize)>>,
        set_calls: std::sync::atomic::AtomicUsize,
        event: Option<EventHandle>,
    }

    // SAFETY: Win32 event handles are thread-safe kernel objects and all other fields are Sync.
    unsafe impl Send for FakeFence {}
    // SAFETY: Win32 event handles are thread-safe kernel objects and all other fields are Sync.
    unsafe impl Sync for FakeFence {}

    impl FakeFence {
        fn new(initial: u64, with_event: bool) -> Self {
            Self {
                completed: std::sync::atomic::AtomicU64::new(initial),
                waiters: Mutex::new(Vec::new()),
                set_calls: std::sync::atomic::AtomicUsize::new(0),
                event: if with_event { EventHandle::new() } else { None },
            }
        }

        fn advance_to(&self, value: u64) {
            self.completed.store(value, Ordering::SeqCst);
            let mut waiters = self.waiters.lock().unwrap();
            let mut i = 0;
            while i < waiters.len() {
                if waiters[i].0 <= value {
                    let (_, handle) = waiters.swap_remove(i);
                    // SAFETY: `handle` comes from `self.event`, which lives for `&self`.
                    unsafe {
                        let _ = windows::Win32::System::Threading::SetEvent(HANDLE(
                            handle as *mut std::ffi::c_void,
                        ));
                    }
                } else {
                    i += 1;
                }
            }
        }
    }

    impl FenceWaitOps for FakeFence {
        fn completed(&self) -> u64 {
            self.completed.load(Ordering::SeqCst)
        }

        fn reset_event(&self) {
            if let Some(ref event) = self.event {
                // SAFETY: valid owned event handle.
                unsafe {
                    let _ = ResetEvent(event.0);
                }
            }
        }

        fn set_event_on_completion(&self, target: u64) -> Result<(), String> {
            self.set_calls.fetch_add(1, Ordering::SeqCst);
            let Some(ref event) = self.event else {
                return Ok(());
            };
            if self.completed() >= target {
                // SAFETY: valid owned event handle.
                unsafe {
                    let _ = windows::Win32::System::Threading::SetEvent(event.0);
                }
            } else {
                self.waiters.lock().unwrap().push((target, event.0.0 as usize));
            }
            Ok(())
        }

        fn wait_event(&self, timeout_ms: u32) -> WaitOutcome {
            let Some(ref event) = self.event else {
                return WaitOutcome::TimedOut;
            };
            // SAFETY: valid owned event handle.
            match unsafe { WaitForSingleObject(event.0, timeout_ms) } {
                WAIT_OBJECT_0 => WaitOutcome::Signaled,
                WAIT_TIMEOUT => WaitOutcome::TimedOut,
                other => WaitOutcome::Failed(other.0),
            }
        }
    }

    #[test]
    fn fence_wait_ignores_stale_event_signals_until_target_completes() {
        // Reproduce #282 #12:
        // 1) Job 1 (target 10) times out on the shared auto-reset event while completed=5.
        // 2) After timeout, target 10 finishes and leaves the event signaled.
        // 3) Job 1b (target 15) was also armed and completes *after* Job 2 starts waiting for 20.
        // Job 2 must ignore both stale WAIT_OBJECT_0 wakeups and only succeed once completed >= 20.
        let fence = std::sync::Arc::new(FakeFence::new(5, true));
        assert!(!wait_for_fence_with(
            fence.as_ref(),
            10,
            true,
            Duration::from_millis(15),
            Duration::from_millis(5),
        ));

        // Leave a stale signal on the shared event, plus another pending waiter at 15.
        fence.advance_to(10);
        assert!(fence.set_event_on_completion(15).is_ok());

        let bg = std::sync::Arc::clone(&fence);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            bg.advance_to(15); // triggers stale WAIT_OBJECT_0 while still < 20
            std::thread::sleep(Duration::from_millis(15));
            bg.advance_to(20); // finally reaches Job 2's target
        });

        let ok = wait_for_fence_with(
            fence.as_ref(),
            20,
            true,
            Duration::from_millis(500),
            Duration::from_millis(50),
        );
        worker.join().unwrap();
        assert!(ok);
        assert_eq!(fence.completed(), 20);
    }

    #[test]
    fn fence_wait_rechecks_when_stale_signal_arrives_without_reset() {
        struct UnresetWaitOps {
            checks: std::sync::atomic::AtomicUsize,
        }
        impl FenceWaitOps for UnresetWaitOps {
            fn completed(&self) -> u64 {
                // First 2 checks (initial + after first WAIT_OBJECT_0) are still < target.
                if self.checks.fetch_add(1, Ordering::SeqCst) < 2 { 10 } else { 20 }
            }
            fn reset_event(&self) {}
            fn set_event_on_completion(&self, _target: u64) -> Result<(), String> {
                Ok(())
            }
            fn wait_event(&self, _timeout_ms: u32) -> WaitOutcome {
                WaitOutcome::Signaled
            }
        }

        let ops = UnresetWaitOps { checks: std::sync::atomic::AtomicUsize::new(0) };
        assert!(wait_for_fence_with(
            &ops,
            20,
            true,
            Duration::from_millis(200),
            Duration::from_millis(20),
        ));
        assert_eq!(ops.checks.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn fence_wait_respects_bounded_timeout_and_device_removal() {
        let fence = FakeFence::new(5, true);
        assert!(!wait_for_fence_with(
            &fence,
            20,
            true,
            Duration::from_millis(25),
            Duration::from_millis(5),
        ));

        // Device removal (u64::MAX) must fail even if target == 20 <= u64::MAX, both with and without event.
        fence.advance_to(u64::MAX);
        assert!(!wait_for_fence_with(
            &fence,
            20,
            true,
            Duration::from_millis(50),
            Duration::from_millis(10),
        ));
        assert!(!wait_for_fence_with(
            &fence,
            20,
            false,
            Duration::from_millis(50),
            Duration::from_millis(10),
        ));

        // Zero target or already-completed fence returns true without arming.
        let idle = FakeFence::new(25, true);
        assert!(wait_for_fence_with(&idle, 0, true, Duration::from_millis(10), Duration::from_millis(5)));
        assert!(wait_for_fence_with(&idle, 25, true, Duration::from_millis(10), Duration::from_millis(5)));
        assert_eq!(idle.set_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn screenshot_schedule_parses_and_triggers_once_per_threshold() {
        assert!(parse_schedule(None).is_empty());
        assert!(parse_schedule(Some(OsStr::new("0, ,abc"))).is_empty());
        assert_eq!(parse_schedule(Some(OsStr::new("120, 45, 120; 90"))), vec![45, 90, 120]);

        let t0 = Instant::now();
        let sched = Schedule::from_value(Some(OsStr::new("10, 20")), t0).expect("schedule");
        assert!(!sched.take_due(t0 + Duration::from_secs(9)));
        assert!(sched.take_due(t0 + Duration::from_secs(10)));
        assert!(!sched.take_due(t0 + Duration::from_secs(15)), "must fire only once per threshold");
        assert!(sched.take_due(t0 + Duration::from_secs(25)));
        assert!(!sched.take_due(t0 + Duration::from_secs(30)));
    }
}
