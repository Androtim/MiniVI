//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Computed convolution commands run on dedicated DSP worker threads
//! and complete there (`VICTORY_DSP_ASYNC`, on unless `0`;
//! `VICTORY_DSP_THREADS`, default 2, range 1..=8; `VICTORY_AUDIO_OFFLOAD=0`
//! disables both APU and DSP offload), as on the console's DSP beside its CPU;
//! non-convolved silence streams complete synchronously when submitted.
//!
//! Mono convolutions of 1024-frame blocks, the only kind the title has been
//! seen to use, are computed here ([`convolve`]): reverb, and the speakers in
//! the world (TVs, phone calls), whose sound goes through the DSP alone.
//! `VICTORY_DSP_CONVOLVE=0` turns that off.
//!
//! Async offload architecture adapted from `ReTerryDavis/ReVIctory` PR `#37`
//! (`073fc17`, `GPL-3.0`).
// shortcut: stereo and 512-frame convolutions and the other block transforms
// are not computed; their outputs are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Mutex, OnceLock};
use std::thread::JoinHandle;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod convolve;

/// Whether mono convolutions are computed (`VICTORY_DSP_CONVOLVE=0`: not).
fn convolve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSP_CONVOLVE").is_none_or(|v| v != "0"))
}

/// What the computed convolutions are scaled by: `VICTORY_DSP_GAIN`, else 2.
/// The hardware's own scaling is not known. With the textbook 1/2048 of the
/// inverse FFT, TVs and phone calls sounded quiet next to the rest of the
/// mix; twice that sounded right by ear.
const GAIN: f32 = 2.0;

fn gain() -> f32 {
    static GAIN_SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN_SET.get_or_init(|| {
        std::env::var("VICTORY_DSP_GAIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(GAIN)
    })
}

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

/// Bounded per-worker queue capacity to prevent unbounded memory growth.
const WORKER_QUEUE_CAPACITY: usize = 256;
/// Upper bound on cached input scratch buffers per stream.
const MAX_SPARE_BUFFERS: usize = 4;

/// Monotonic activation ID for deterministic per-stream worker sharding.
static NEXT_STREAM_ID: AtomicU32 = AtomicU32::new(0);
/// Commands submitted while the stream's previous block was still running.
static LATE: AtomicU64 = AtomicU64::new(0);

/// Pure helper for env opt-out parsing (`VICTORY_AUDIO_OFFLOAD` and `VICTORY_DSP_ASYNC`).
fn async_enabled_from(global: Option<&str>, module: Option<&str>) -> bool {
    global.is_none_or(|v| v.trim() != "0") && module.is_none_or(|v| v.trim() != "0")
}

/// `VICTORY_AUDIO_OFFLOAD` / `VICTORY_DSP_ASYNC` (on unless `0`); disabled by
/// default in unit tests unless a test explicitly enables async mode.
fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let global = std::env::var("VICTORY_AUDIO_OFFLOAD").ok();
        let module = std::env::var("VICTORY_DSP_ASYNC").ok();
        let on = !cfg!(test) && async_enabled_from(global.as_deref(), module.as_deref());
        tracing::info!(
            on,
            threads = threads(),
            "audio DSP: convolution on worker threads (VICTORY_DSP_ASYNC / VICTORY_AUDIO_OFFLOAD)"
        );
        on
    })
}

/// `VICTORY_DSP_THREADS` (default 2, clamped to 1..=8).
fn threads() -> usize {
    std::env::var("VICTORY_DSP_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(2, |n| n.clamp(1, 8))
}

#[cfg(windows)]
fn raise_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: current thread pseudo-handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
}

#[cfg(not(windows))]
fn raise_priority() {}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: u32,
    result: AtomicI32,
}

/// Returns whether half-open byte ranges `[a_start, a_end)` and
/// `[b_start, b_end)` overlap.
fn ranges_overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start < b_end && b_start < a_end
}

pub struct Stream {
    dsp: *mut Dsp,
    id: u32,
    frames: u32,
    channels: u32,
    /// Read by the title; `submitted` written by the submitting thread,
    /// `result` and `completed` written atomically by whichever thread runs
    /// the command.
    status: Box<Status>,
    /// Whether this stream has an active convolver.
    has_convolver: bool,
    /// Commands run on worker threads ([`asynchronous`]: convolved streams).
    asynchronous: bool,
    /// Commands submitted to worker threads and not yet completed.
    in_flight: AtomicU32,
    /// Active output byte ranges `(ticket, start, end)` for in-flight async
    /// jobs on this stream. Checked only on the overrun path (`in_flight > 0`)
    /// so a late in-place submission (`input == prev.output`) waits for the
    /// worker's write to finish instead of aliasing `&[f32]` with `&mut [f32]`.
    active_outputs: Mutex<Vec<(u32, usize, usize)>>,
    /// Set for a stream whose convolution is computed; accessed by one worker
    /// shard in FIFO order so lock contention is zero.
    convolver: Mutex<Option<convolve::Convolver>>,
    /// Reusable input copy buffers (avoids per-block heap allocations and
    /// prevents aliasing when `command.input == command.output`).
    spare: Mutex<Vec<Vec<f32>>>,
}

/// One submitted DSP block.
struct Job {
    stream: *const Stream,
    /// Copy of the input block (`None` when silence / no convolver).
    input: Option<Vec<f32>>,
    gain: f32,
    output: *mut f32,
    ticket: u32,
}

// SAFETY: `XDspDeactivate` waits for `stream.in_flight` to reach 0 before
// freeing `Stream`; the output buffer belongs to the title and is untouched
// by the title until `status.completed` reaches `ticket`.
unsafe impl Send for Job {}

/// Bounded worker thread pool with deterministic per-stream sharding and
/// clean shutdown support.
struct WorkerPool {
    senders: Vec<Mutex<Option<SyncSender<Job>>>>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl WorkerPool {
    fn new(count: usize, queue_capacity: usize) -> Self {
        let count = count.max(1);
        let queue_capacity = queue_capacity.max(1);
        let mut senders = Vec::with_capacity(count);
        let mut handles = Vec::with_capacity(count);
        for i in 0..count {
            let (tx, rx) = sync_channel::<Job>(queue_capacity);
            let handle = std::thread::Builder::new()
                .name(format!("victory-dsp-{i}"))
                .spawn(move || {
                    raise_priority();
                    while let Ok(job) = rx.recv() {
                        run_job(job);
                    }
                })
                .expect("audio DSP thread");
            senders.push(Mutex::new(Some(tx)));
            handles.push(handle);
        }
        Self {
            senders,
            handles: Mutex::new(handles),
        }
    }

    fn submit(&self, stream_id: usize, job: Job) -> Result<(), Job> {
        let tx = {
            let guard = self.senders[stream_id % self.senders.len()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        let Some(tx) = tx else {
            return Err(job);
        };
        tx.send(job).map_err(|e| e.0)
    }

    fn shutdown(&self) {
        for slot in &self.senders {
            slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        let handles = {
            let mut guard = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Process-wide DSP worker pool, created on first asynchronous stream.
/// Stored in a `OnceLock` so `ExitProcess` never blocks on a thread join
/// under the Windows loader lock.
fn workers() -> &'static WorkerPool {
    static WORKERS: OnceLock<WorkerPool> = OnceLock::new();
    WORKERS.get_or_init(|| WorkerPool::new(threads(), WORKER_QUEUE_CAPACITY))
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let (ir, ir_floats) = (desc.ir, desc.ir_floats);
    let convolver = if convolve_on() && kind == CONVOLUTION && channels == 1 && frames == 0x400 && !ir.is_null() {
        // SAFETY: the title's description says the impulse response holds this many floats.
        convolve::Convolver::new(unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) })
    } else {
        None
    };
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        computed = convolver.is_some(),
        "audio DSP stream activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let id = NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed);
    let has_convolver = convolver.is_some();
    let samples = (desc.frames * desc.channels) as usize;
    let spare = if has_convolver {
        vec![vec![0.0f32; samples]]
    } else {
        Vec::new()
    };
    let new = Box::new(Stream {
        dsp,
        id,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: 0,
            result: AtomicI32::new(S_OK),
        }),
        has_convolver,
        asynchronous: has_convolver && asynchronous(),
        in_flight: AtomicU32::new(0),
        active_outputs: Mutex::new(Vec::new()),
        convolver: Mutex::new(convolver),
        spare: Mutex::new(spare),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(std::ptr::from_ref(new.status.as_ref()));
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let in_flight = unsafe { &(*stream).in_flight };
    let since = std::time::Instant::now();
    let mut spins = 0u32;
    while in_flight.load(Ordering::Acquire) != 0 {
        if since.elapsed() > std::time::Duration::from_secs(5) {
            tracing::warn!(
                "audio DSP: stream commands still running after 5 s; keeping stream allocation"
            );
            return S_OK;
        }
        spins = spins.saturating_add(1);
        if spins <= 64 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
    // SAFETY: as above; no command for this stream is in flight anymore.
    let stream = unsafe { Box::from_raw(stream) };
    if stream.has_convolver {
        tracing::debug!(
            stream = stream.id,
            on_worker_threads = stream.asynchronous,
            late_commands_all_streams = LATE.load(Ordering::Relaxed),
            "audio DSP stream deactivated"
        );
    }
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Submits one block of work: computed convolution streams run on worker
/// threads ([`asynchronous`]) and complete there; non-convolved streams
/// zero-fill their output and complete synchronously at once.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command. Shared ref
    // because a worker thread may still be finishing the previous block.
    let (s, command) = unsafe { (&*stream, &*command) };
    let next = s.status.submitted.load(Ordering::Relaxed).wrapping_add(1);
    let samples = (s.frames * s.channels) as usize;
    let byte_len = samples * std::mem::size_of::<f32>();
    let input = if s.has_convolver && !command.output.is_null() && !command.input.is_null() {
        // Fast path: skip when no async job is in flight (`Acquire` pairs with
        // the worker's `AcqRel` `in_flight` decrement after output writes).
        // On an overrun (`in_flight > 0`), wait if `command.input` overlaps any
        // active worker output buffer so `&[f32]` never aliases `&mut [f32]`.
        if s.asynchronous && s.in_flight.load(Ordering::Acquire) != 0 {
            let in_start = command.input as usize;
            let in_end = in_start.saturating_add(byte_len);
            let mut spins = 0u32;
            loop {
                let overlaps = {
                    let active = s.active_outputs.lock().unwrap_or_else(|e| e.into_inner());
                    active
                        .iter()
                        .any(|&(_, out_start, out_end)| ranges_overlap(in_start, in_end, out_start, out_end))
                };
                if !overlaps {
                    break;
                }
                spins = spins.saturating_add(1);
                if spins <= 64 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
        }
        // SAFETY: the title's input buffer holds one block of the stream and
        // does not overlap any in-flight worker output buffer; copy now so
        // in-place convolution (`input == output`) never aliases.
        let raw_in = unsafe { std::slice::from_raw_parts(command.input, samples) };
        let mut block = s
            .spare
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        block.resize(samples, 0.0);
        block.copy_from_slice(raw_in);
        Some(block)
    } else {
        None
    };
    let job = Job {
        stream: s,
        input,
        gain: command.gains[0] * gain(),
        output: command.output,
        ticket: next,
    };
    s.status.submitted.store(next, Ordering::Release);
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    if s.asynchronous {
        if !command.output.is_null() {
            let out_start = command.output as usize;
            let out_end = out_start.saturating_add(byte_len);
            s.active_outputs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((next, out_start, out_end));
        }
        if s.in_flight.fetch_add(1, Ordering::AcqRel) != 0 {
            let late = LATE.fetch_add(1, Ordering::Relaxed);
            if late < 5 {
                tracing::warn!(
                    ticket = next,
                    "audio DSP: block submitted while previous block still runs on worker threads"
                );
            }
        }
        if let Err(job) = workers().submit(s.id as usize, job) {
            run_job(job);
        }
    } else {
        run_job(job);
    }
    S_OK
}

/// Runs one DSP block with panic isolation and publishes completion with a
/// `Release` fence before writing `status.completed`.
fn run_job(job: Job) {
    let Job {
        stream,
        input,
        gain: block_gain,
        output,
        ticket,
    } = job;
    // SAFETY: `XDspDeactivate` waits for `in_flight == 0` before freeing `Stream`.
    let s = unsafe { &*stream };
    let samples = (s.frames * s.channels) as usize;
    let mut job_result = S_OK;
    let exec = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !output.is_null() {
            if let Some(inp) = input.as_deref() {
                let mut guard = s.convolver.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(convolver) = guard.as_mut() {
                    // SAFETY: the title's output buffer holds one block of the stream.
                    let out = unsafe { std::slice::from_raw_parts_mut(output, samples) };
                    convolver.process(inp, out, block_gain);
                } else {
                    // SAFETY: the title's output buffer holds one block of the stream.
                    unsafe { std::ptr::write_bytes(output, 0, samples) };
                }
            } else {
                // SAFETY: the title's output buffer holds one block of the stream.
                unsafe { std::ptr::write_bytes(output, 0, samples) };
            }
        }
    }));
    if exec.is_err() {
        tracing::error!(stream = s.id, ticket, "audio DSP: panic while processing block");
        if !output.is_null() {
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(output, 0, samples) };
        }
        job_result = E_FAIL;
    }
    if s.asynchronous && !output.is_null() {
        let mut active = s.active_outputs.lock().unwrap_or_else(|e| e.into_inner());
        active.retain(|&(t, _, _)| t != ticket);
    }
    if let Some(block) = input {
        let mut spare = s.spare.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < MAX_SPARE_BUFFERS {
            spare.push(block);
        }
    }
    // Atomic `Release` store on `completed` guarantees all output samples and
    // `result` are visible to title threads polling `completed` with `Acquire`.
    s.status.result.store(job_result, Ordering::Relaxed);
    s.status.completed.store(ticket, Ordering::Release);
    if s.asynchronous {
        s.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe {
            (
                (*status).completed.load(Ordering::Acquire),
                (*status).result.load(Ordering::Relaxed),
            )
        };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_mono_convolution_is_computed() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), 0x10_0000, 24, 0x80, 1, &mut dsp), S_OK);
        // a response of one sample, 0.5, two samples late
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let input: Vec<f32> = (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect();
        let mut output = vec![0f32; 0x400];
        let command = Command { gains: [1.0, 1.0], input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain();
            assert!((output[n] - want).abs() < 1e-4, "sample {n}: {} vs {want}", output[n]);
        }
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    /// Mono convolution blocks run on worker threads produce bit-for-bit
    /// identical output to synchronous execution, in order, with in-place
    /// buffers and `Release`/`Acquire` ticket completion visibility.
    #[test]
    fn convolves_on_our_threads_as_at_once() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                8,
                1,
                &mut dsp
            ),
            S_OK
        );
        let p = 0x400usize;
        let taps = 6 * p;
        let time_ir: Vec<f32> = (0..taps)
            .map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * (-(i as f32) / 1500.0).exp())
            .collect();
        let ir = convolve::layout(&time_ir);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: p as u32,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let blocks = 40;
        let mut outputs = Vec::new();
        for on_threads in [false, true] {
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            // SAFETY: freshly activated stream, before any command.
            unsafe { (*stream).asynchronous = on_threads };
            let mut all = Vec::new();
            for b in 0..blocks {
                let mut block: Vec<f32> = (0..p)
                    .map(|i| {
                        (((i + 13 * b) * 7919 % 211) as f32 / 211.0 - 0.5)
                            * if b % 9 == 4 { 0.0 } else { 1.0 }
                    })
                    .collect();
                let command = Command {
                    gains: [((b % 3) + 1) as f32 / 3.0, 1.0],
                    input: block.as_ptr(),
                    output: block.as_mut_ptr(),
                    reserved: 0,
                };
                let mut ticket = 0;
                assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
                assert_eq!(ticket, b as u32 + 1);
                let since = std::time::Instant::now();
                // SAFETY: the stream's status block (`Acquire` pairs with the
                // worker's `Release` store on `completed`).
                while unsafe { (*status).completed.load(Ordering::Acquire) } != ticket {
                    assert!(since.elapsed().as_secs() < 10, "block {b} never completed");
                    std::thread::yield_now();
                }
                // SAFETY: `completed == ticket` observed with `Acquire`.
                let res = unsafe { (*status).result.load(Ordering::Relaxed) };
                assert_eq!(res, S_OK);
                all.extend_from_slice(&block);
            }
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert!(all.iter().any(|v| v.abs() > 1e-3), "expected non-silent output");
            outputs.push(all);
        }
        assert!(
            outputs[0]
                .iter()
                .map(|v| v.to_bits())
                .eq(outputs[1].iter().map(|v| v.to_bits())),
            "async convolution output differs from synchronous path"
        );
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn opt_out_env_disables_async_offload() {
        assert!(async_enabled_from(None, None));
        assert!(async_enabled_from(Some("1"), Some("1")));
        assert!(!async_enabled_from(Some("0"), None));
        assert!(!async_enabled_from(Some(" 0 "), Some("1")));
        assert!(!async_enabled_from(None, Some("0")));
        assert!(!async_enabled_from(Some("1"), Some(" 0 ")));
    }

    #[test]
    fn worker_pool_clean_shutdown_drains_and_rejects_after_close() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                8,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = convolve::layout(&[0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        // SAFETY: freshly activated stream, mutated before any shared borrow.
        unsafe { (*stream).asynchronous = true };
        // SAFETY: freshly activated stream.
        let s = unsafe { &*stream };
        let pool = WorkerPool::new(2, 8);
        let mut out = vec![0.0f32; 0x400];
        s.in_flight.fetch_add(1, Ordering::AcqRel);
        let job = Job {
            stream: s,
            input: Some(vec![1.0f32; 0x400]),
            gain: 1.0,
            output: out.as_mut_ptr(),
            ticket: 1,
        };
        assert!(pool.submit(s.id as usize, job).is_ok());
        pool.shutdown();

        // SAFETY: `pool.shutdown()` joined all workers.
        assert_eq!(unsafe { (*status).completed.load(Ordering::Acquire) }, 1);
        assert_eq!(s.in_flight.load(Ordering::Acquire), 0);
        assert!((out[1] - 0.5).abs() < 1e-4);

        // After shutdown, submit returns Err(job) so the caller can run inline.
        s.in_flight.fetch_add(1, Ordering::AcqRel);
        let fallback_job = Job {
            stream: s,
            input: Some(vec![1.0f32; 0x400]),
            gain: 1.0,
            output: out.as_mut_ptr(),
            ticket: 2,
        };
        let returned = pool
            .submit(s.id as usize, fallback_job)
            .expect_err("expected closed pool");
        run_job(returned);
        assert_eq!(unsafe { (*status).completed.load(Ordering::Acquire) }, 2);
        assert_eq!(s.in_flight.load(Ordering::Acquire), 0);

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn status_abi_layout_is_16_bytes_atomic() {
        assert_eq!(std::mem::size_of::<Status>(), 16);
        assert_eq!(std::mem::align_of::<Status>(), 4);
        assert_eq!(std::mem::offset_of!(Status, submitted), 0);
        assert_eq!(std::mem::offset_of!(Status, completed), 4);
        assert_eq!(std::mem::offset_of!(Status, reserved), 8);
        assert_eq!(std::mem::offset_of!(Status, result), 12);
    }

    /// Late in-place overrun (`command.input == prev.output` while `in_flight > 0`)
    /// waits for the overlapping worker write to finish (producing bit-for-bit
    /// identical results to sync), while a disjoint double-buffered overrun
    /// submits without blocking.
    #[test]
    fn late_in_place_overrun_waits_for_overlap_and_allows_disjoint_pipelining() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                8,
                1,
                &mut dsp
            ),
            S_OK
        );
        let p = 0x400usize;
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: p as u32,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let input1: Vec<f32> = (0..p).map(|i| ((i % 11) as f32 - 5.0) / 10.0).collect();

        // Compute synchronous reference: Block 1 (`input1 -> buf`), then
        // Block 2 (`buf -> buf`, using Block 1's output as Block 2's input).
        let mut expected_buf = vec![0.0f32; p];
        {
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            // SAFETY: freshly activated stream.
            unsafe { (*stream).asynchronous = false };
            let c1 = Command {
                gains: [1.0, 1.0],
                input: input1.as_ptr(),
                output: expected_buf.as_mut_ptr(),
                reserved: 0,
            };
            let c2 = Command {
                gains: [1.0, 1.0],
                input: expected_buf.as_ptr(),
                output: expected_buf.as_mut_ptr(),
                reserved: 0,
            };
            assert_eq!(XDspSubmitCommand(stream, &c1, std::ptr::null_mut()), S_OK);
            assert_eq!(XDspSubmitCommand(stream, &c2, std::ptr::null_mut()), S_OK);
            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        // Now run asynchronously: stall Block 1 by holding `convolver` lock
        // on a helper thread so Block 2 (overlapping `buf`) is guaranteed to
        // hit the `in_flight > 0` overlap wait path, and verify a disjoint
        // Block 1b (`disjoint_in -> disjoint_out`) does NOT block.
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        // SAFETY: freshly activated stream, before any shared borrow.
        unsafe { (*stream).asynchronous = true };
        // SAFETY: valid activated stream.
        let s = unsafe { &*stream };

        let mut buf = vec![0.0f32; p];
        let disjoint_in = vec![0.25f32; p];
        let mut disjoint_out = vec![0.0f32; p];

        // Acquire the convolver lock on the main thread first so Block 1 is
        // guaranteed to stall on the worker thread while we test disjoint
        // pipelining, then release it from a timed helper thread before
        // submitting the overlapping Block 2.
        let guard = s.convolver.lock().unwrap();
        let c1 = Command {
            gains: [1.0, 1.0],
            input: input1.as_ptr(),
            output: buf.as_mut_ptr(),
            reserved: 0,
        };
        let mut t1 = 0;
        assert_eq!(XDspSubmitCommand(stream, &c1, &mut t1), S_OK);
        assert_eq!(t1, 1);
        assert_eq!(s.in_flight.load(Ordering::Acquire), 1);

        // Disjoint double-buffered submission must NOT block even while Block 1
        // is stalled holding `convolver`!
        let c_disjoint = Command {
            gains: [1.0, 1.0],
            input: disjoint_in.as_ptr(),
            output: disjoint_out.as_mut_ptr(),
            reserved: 0,
        };
        let mut t_disjoint = 0;
        assert_eq!(XDspSubmitCommand(stream, &c_disjoint, &mut t_disjoint), S_OK);
        assert_eq!(t_disjoint, 2);
        assert_eq!(s.in_flight.load(Ordering::Acquire), 2);

        // Release `convolver` so Blocks 1 and 2 drain, then wait for ticket 2
        // to finish cleanly.
        drop(guard);
        let since = std::time::Instant::now();
        while unsafe { (*status).completed.load(Ordering::Acquire) } != t_disjoint {
            assert!(since.elapsed().as_secs() < 5, "disjoint block never completed");
            std::thread::yield_now();
        }
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Now test overlapping late in-place overrun on a fresh stream so its
        // convolver state matches the 2-block sync reference bit-for-bit.
        let (mut status2, mut stream2) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status2, &mut stream2), S_OK);
        // SAFETY: freshly activated stream, before any shared borrow.
        unsafe { (*stream2).asynchronous = true };

        let stream2_addr = stream2 as usize;
        let ready = std::sync::Arc::new(std::sync::Barrier::new(2));
        let ready_worker = ready.clone();
        let release_thread = std::thread::spawn(move || {
            // SAFETY: stream2 stays alive until `XDspDeactivate` after join.
            let s2 = unsafe { &*(stream2_addr as *const Stream) };
            let _g = s2.convolver.lock().unwrap();
            ready_worker.wait();
            std::thread::sleep(std::time::Duration::from_millis(30));
        });
        ready.wait();

        let mut async_buf = vec![0.0f32; p];
        let c1 = Command {
            gains: [1.0, 1.0],
            input: input1.as_ptr(),
            output: async_buf.as_mut_ptr(),
            reserved: 0,
        };
        let c2 = Command {
            gains: [1.0, 1.0],
            input: async_buf.as_ptr(),
            output: async_buf.as_mut_ptr(),
            reserved: 0,
        };
        let mut t1 = 0;
        let mut t2 = 0;
        assert_eq!(XDspSubmitCommand(stream2, &c1, &mut t1), S_OK);
        // Block 2 reads `async_buf` while Block 1 is still writing `async_buf`;
        // `XDspSubmitCommand` must wait for Block 1 to finish writing before
        // copying `async_buf`.
        assert_eq!(XDspSubmitCommand(stream2, &c2, &mut t2), S_OK);
        assert_eq!((t1, t2), (1, 2));
        release_thread.join().unwrap();

        let since = std::time::Instant::now();
        while unsafe { (*status2).completed.load(Ordering::Acquire) } != t2 {
            assert!(since.elapsed().as_secs() < 5, "block 2 never completed");
            std::thread::yield_now();
        }
        assert_eq!(unsafe { (*status2).result.load(Ordering::Relaxed) }, S_OK);
        assert!(
            async_buf
                .iter()
                .map(|v| v.to_bits())
                .eq(expected_buf.iter().map(|v| v.to_bits())),
            "late in-place overrun output differs from synchronous reference"
        );

        assert_eq!(XDspDeactivate(stream2), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
