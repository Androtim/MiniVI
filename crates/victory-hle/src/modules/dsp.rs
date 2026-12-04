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

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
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
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    id: u32,
    frames: u32,
    channels: u32,
    /// Read by the title; `submitted` written by the submitting thread,
    /// `result` and `completed` written by whichever thread runs the command.
    status: Box<UnsafeCell<Status>>,
    /// Whether this stream has an active convolver.
    has_convolver: bool,
    /// Commands run on worker threads ([`asynchronous`]: convolved streams).
    asynchronous: bool,
    /// Commands submitted to worker threads and not yet completed.
    in_flight: AtomicU32,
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
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        })),
        has_convolver,
        asynchronous: has_convolver && asynchronous(),
        in_flight: AtomicU32::new(0),
        convolver: Mutex::new(convolver),
        spare: Mutex::new(spare),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(new.status.get().cast_const());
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
    let status = s.status.get();
    // SAFETY: only the title's submitting thread writes `submitted`.
    let next = unsafe { std::ptr::read_volatile(&raw const (*status).submitted) }.wrapping_add(1);
    let samples = (s.frames * s.channels) as usize;
    let input = if s.has_convolver && !command.output.is_null() && !command.input.is_null() {
        // SAFETY: the title's input buffer holds one block of the stream;
        // copy now so in-place convolution (`input == output`) never aliases.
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
    // SAFETY: the status block is read by title code on other threads.
    unsafe { std::ptr::write_volatile(&raw mut (*status).submitted, next) };
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    if s.asynchronous {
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
    if let Some(block) = input {
        let mut spare = s.spare.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < MAX_SPARE_BUFFERS {
            spare.push(block);
        }
    }
    let status = s.status.get();
    // SAFETY: the status block is read by title code on other threads; the
    // `Release` fence guarantees all output samples and `result` are visible
    // before `completed` advances to `ticket`.
    unsafe {
        std::ptr::write_volatile(&raw mut (*status).result, job_result);
        std::sync::atomic::fence(Ordering::Release);
        std::ptr::write_volatile(&raw mut (*status).completed, ticket);
    }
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
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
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
                // SAFETY: the stream's status block.
                while unsafe { std::ptr::read_volatile(&(*status).completed) } != ticket {
                    assert!(since.elapsed().as_secs() < 10, "block {b} never completed");
                    std::thread::yield_now();
                }
                std::sync::atomic::fence(Ordering::Acquire);
                // SAFETY: `completed == ticket` observed with `Acquire` fence.
                let res = unsafe { std::ptr::read_volatile(&(*status).result) };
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
        // SAFETY: freshly activated stream.
        let s = unsafe { &*stream };
        let pool = WorkerPool::new(2, 8);
        let mut out = vec![0.0f32; 0x400];
        s.in_flight.fetch_add(1, Ordering::AcqRel);
        // SAFETY: stream has not been used yet.
        unsafe { (*stream).asynchronous = true };
        let job = Job {
            stream: s,
            input: Some(vec![1.0f32; 0x400]),
            gain: 1.0,
            output: out.as_mut_ptr(),
            ticket: 1,
        };
        assert!(pool.submit(s.id as usize, job).is_ok());
        pool.shutdown();

        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `pool.shutdown()` joined all workers.
        assert_eq!(unsafe { std::ptr::read_volatile(&(*status).completed) }, 1);
        assert_eq!(s.in_flight.load(Ordering::Acquire), 0);
        assert!((out[1] - 0.5).abs() < 1e-4);

        // After shutdown, submit returns Err(job) so caller can run inline.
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
        assert_eq!(unsafe { std::ptr::read_volatile(&(*status).completed) }, 2);
        assert_eq!(s.in_flight.load(Ordering::Acquire), 0);

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
