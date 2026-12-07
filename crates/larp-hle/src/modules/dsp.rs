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
//! and complete there (`LARP_DSP_ASYNC`, on unless `0`; `LARP_DSP_THREADS`,
//! default 2, range 1..=8; `LARP_AUDIO_OFFLOAD=0` disables both APU and DSP
//! offload), while unsupported/disabled streams complete synchronously as
//! silence. Async offload architecture ported from MiniVI Wave 8B (`1193611`) /
//! `ReTerryDavis/ReVIctory` PR `#37` (`073fc17`, `GPL-3.0-or-later`); `audio_gain = 1`
//! clipping fix (`IFFT_SCALE = 1.0 / FFT_SIZE`, `LARP_DSP_GAIN`,
//! `LARP_DSP_CONVOLVE`) eliminates 2x (+6 dB) convolution overdrive clipping.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution with a 2048-point radix-2 FFT.
//! Unsupported stream kinds, channel counts, or block sizes output silence.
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

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;
const FFT_SIZE: usize = 2048;
const HALF_BINS: usize = 1024;
const FFT_LOG2: u32 = 11;
const IR_SENTINEL: u32 = 0xFFFF_ACE1;
/// Unscaled `2048`-point circular FFT followed by IFFT sums to `2048` (`N`),
/// not `N / 2`: scaling by `1.0 / FFT_SIZE` fixes the 2x (+6 dB) overdrive
/// clipping that crackled loud mono speaker convolutions.
const IFFT_SCALE: f32 = 1.0 / (FFT_SIZE as f32);

/// Bounded per-worker queue capacity to prevent unbounded memory growth.
const WORKER_QUEUE_CAPACITY: usize = 256;
/// Upper bound on cached input scratch buffers per stream.
const MAX_SPARE_BUFFERS: usize = 4;

/// Monotonic activation ID for deterministic per-stream worker sharding.
static NEXT_STREAM_ID: AtomicU32 = AtomicU32::new(0);
/// Commands submitted while the stream's previous block was still running.
static LATE: AtomicU64 = AtomicU64::new(0);

/// Pure parser for `LARP_AUDIO_OFFLOAD` / `LARP_DSP_ASYNC`.
fn async_enabled_from(global: Option<&str>, module: Option<&str>) -> bool {
    global.is_none_or(|v| v.trim() != "0") && module.is_none_or(|v| v.trim() != "0")
}

/// Pure parser for `LARP_DSP_CONVOLVE` (`0`/`off`/`false`/`no` disables convolution).
fn convolve_enabled_from(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Pure parser for `LARP_DSP_GAIN` (0.0..=4.0, default 1.0).
fn gain_from(value: Option<&str>) -> f32 {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|g| g.is_finite())
        .map_or(1.0, |g| g.clamp(0.0, 4.0))
}

fn convolve_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| convolve_enabled_from(std::env::var("LARP_DSP_CONVOLVE").ok().as_deref()))
}

fn dsp_gain() -> f32 {
    static GAIN: OnceLock<f32> = OnceLock::new();
    *GAIN.get_or_init(|| gain_from(std::env::var("LARP_DSP_GAIN").ok().as_deref()))
}

/// `LARP_AUDIO_OFFLOAD` / `LARP_DSP_ASYNC` (on unless `0`); disabled by
/// default in unit tests unless a test explicitly enables async mode.
fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let global = std::env::var("LARP_AUDIO_OFFLOAD").ok();
        let module = std::env::var("LARP_DSP_ASYNC").ok();
        let on = !cfg!(test) && async_enabled_from(global.as_deref(), module.as_deref());
        tracing::info!(
            on,
            threads = threads(),
            convolve = convolve_on(),
            gain = dsp_gain(),
            "audio DSP: convolution workers configured (LARP_DSP_ASYNC / LARP_DSP_CONVOLVE / LARP_DSP_GAIN)"
        );
        on
    })
}

/// `LARP_DSP_THREADS` (default 2, clamped to 1..=8).
fn threads() -> usize {
    std::env::var("LARP_DSP_THREADS")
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

struct FftPlan {
    bit_rev: [u16; FFT_SIZE],
    fwd_re: Vec<f32>,
    fwd_im: Vec<f32>,
    inv_re: Vec<f32>,
    inv_im: Vec<f32>,
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev = [0u16; FFT_SIZE];
        let shift = u16::BITS - FFT_LOG2;
        for i in 0..FFT_SIZE {
            bit_rev[i] = (i as u16).reverse_bits() >> shift;
        }
        let mut fwd_re = Vec::with_capacity(FFT_SIZE - 1);
        let mut fwd_im = Vec::with_capacity(FFT_SIZE - 1);
        let mut inv_re = Vec::with_capacity(FFT_SIZE - 1);
        let mut inv_im = Vec::with_capacity(FFT_SIZE - 1);
        for stage in 0..FFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_re.push(c);
                fwd_im.push(-s);
                inv_re.push(c);
                inv_im.push(s);
            }
        }
        FftPlan {
            bit_rev,
            fwd_re,
            fwd_im,
            inv_re,
            inv_im,
        }
    })
}

#[inline(always)]
fn fft_butterfly_block(
    are: &mut [f32],
    aim: &mut [f32],
    bre: &mut [f32],
    bim: &mut [f32],
    wr: &[f32],
    wi: &[f32],
) {
    let len = are
        .len()
        .min(aim.len())
        .min(bre.len())
        .min(bim.len())
        .min(wr.len())
        .min(wi.len());
    let are = &mut are[..len];
    let aim = &mut aim[..len];
    let bre = &mut bre[..len];
    let bim = &mut bim[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (are[k], aim[k]);
        let (br, bi) = (bre[k], bim[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let tr = br * cr - bi * ci;
        let ti = br * ci + bi * cr;
        are[k] = ar + tr;
        aim[k] = ai + ti;
        bre[k] = ar - tr;
        bim[k] = ai - ti;
    }
}

/// In-place radix-2 DIT FFT over split real/imaginary arrays (unnormalized for
/// both forward and inverse) so butterfly stages auto-vectorize cleanly.
fn fft(re: &mut [f32; FFT_SIZE], im: &mut [f32; FFT_SIZE], inverse: bool) {
    let plan = fft_plan();
    for i in 0..FFT_SIZE {
        let j = plan.bit_rev[i] as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let (tw_re, tw_im) = if inverse {
        (plan.inv_re.as_slice(), plan.inv_im.as_slice())
    } else {
        (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
    };
    // Stage 0 (half = 1): twiddle is (1.0, 0.0).
    for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
        let (ar, br) = (rc[0], rc[1]);
        let (ai, bi) = (ic[0], ic[1]);
        rc[0] = ar + br;
        rc[1] = ar - br;
        ic[0] = ai + bi;
        ic[1] = ai - bi;
    }
    // Stage 1 (half = 2): two butterflies per 4-element block.
    let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
        let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
        let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
        rc[0] = a0r + t0r;
        ic[0] = a0i + t0i;
        rc[2] = a0r - t0r;
        ic[2] = a0i - t0i;
        rc[1] = a1r + t1r;
        ic[1] = a1i + t1i;
        rc[3] = a1r - t1r;
        ic[3] = a1i - t1i;
    }
    for stage in 2..FFT_LOG2 {
        let half = 1usize << stage;
        let step = half << 1;
        let wr = &tw_re[(half - 1)..(half - 1 + half)];
        let wi = &tw_im[(half - 1)..(half - 1 + half)];
        for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
            let (are, bre) = rc.split_at_mut(half);
            let (aim, bim) = ic.split_at_mut(half);
            fft_butterfly_block(are, aim, bre, bim, wr, wi);
        }
    }
}

struct ConvolutionState {
    ir_re: Vec<f32>,
    ir_im: Vec<f32>,
    num_partitions: usize,
    ring_re: Vec<f32>,
    ring_im: Vec<f32>,
    ring_head: usize,
    fft_re: Box<[f32; FFT_SIZE]>,
    fft_im: Box<[f32; FFT_SIZE]>,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 1024-sample convolution.
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, frames, channels, ir_floats, ir) =
            (desc.kind, desc.frames, desc.channels, desc.ir_floats, desc.ir);
        if kind != CONVOLUTION || channels != 1 || frames != BLOCK_SIZE as u32 || ir.is_null() {
            return None;
        }
        let mut num_partitions = (ir_floats as usize) / FFT_SIZE;
        if num_partitions == 0 {
            return None;
        }
        // SAFETY: `ir` is non-null and the title provides at least `ir_floats` f32 values.
        let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_partitions * FFT_SIZE) };
        if ir_slice[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return None;
        }
        let mut ir_re = Vec::with_capacity(num_partitions * HALF_BINS);
        let mut ir_im = Vec::with_capacity(num_partitions * HALF_BINS);
        for p in 0..num_partitions {
            let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
            for b in 0..HALF_BINS {
                ir_re.push(part[2 * b]);
                ir_im.push(part[2 * b + 1]);
            }
        }
        Some(Self {
            ir_re,
            ir_im,
            num_partitions,
            ring_re: vec![0.0; num_partitions * HALF_BINS],
            ring_im: vec![0.0; num_partitions * HALF_BINS],
            ring_head: 0,
            fft_re: Box::new([0.0; FFT_SIZE]),
            fft_im: Box::new([0.0; FFT_SIZE]),
        })
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        self.fft_re[..BLOCK_SIZE].copy_from_slice(&input[..BLOCK_SIZE]);
        self.fft_re[BLOCK_SIZE..].fill(0.0);
        self.fft_im.fill(0.0);

        fft(&mut self.fft_re, &mut self.fft_im, false);

        let head = self.ring_head;
        let head_offset = head * HALF_BINS;
        self.ring_re[head_offset..head_offset + HALF_BINS].copy_from_slice(&self.fft_re[..HALF_BINS]);
        self.ring_im[head_offset..head_offset + HALF_BINS].copy_from_slice(&self.fft_im[..HALF_BINS]);

        let split = head_offset + HALF_BINS;
        let (ring_re_first, ring_re_second) = self.ring_re.split_at(split);
        let (ring_im_first, ring_im_second) = self.ring_im.split_at(split);
        let (ir_re_first, ir_re_second) = self.ir_re.split_at(split);
        let (ir_im_first, ir_im_second) = self.ir_im.split_at(split);

        let acc_re = &mut self.fft_re[..HALF_BINS];
        let acc_im = &mut self.fft_im[..HALF_BINS];
        acc_re.fill(0.0);
        acc_im.fill(0.0);
        for (rr, ri, ir, ii) in [
            (ring_re_first, ring_im_first, ir_re_first, ir_im_first),
            (ring_re_second, ring_im_second, ir_re_second, ir_im_second),
        ] {
            for (((xr, xi), ir_p), ii_p) in rr
                .chunks_exact(HALF_BINS)
                .rev()
                .zip(ri.chunks_exact(HALF_BINS).rev())
                .zip(ir.chunks_exact(HALF_BINS))
                .zip(ii.chunks_exact(HALF_BINS))
            {
                for b in 0..HALF_BINS {
                    let (xr, xi, ir_v, ii_v) = (xr[b], xi[b], ir_p[b], ii_p[b]);
                    acc_re[b] += xr * ir_v - xi * ii_v;
                    acc_im[b] += xr * ii_v + xi * ir_v;
                }
            }
        }

        self.ring_head = if head + 1 == self.num_partitions {
            0
        } else {
            head + 1
        };

        self.fft_re[HALF_BINS] = 0.0;
        self.fft_im[HALF_BINS] = 0.0;
        for b in 1..HALF_BINS {
            self.fft_re[FFT_SIZE - b] = self.fft_re[b];
            self.fft_im[FFT_SIZE - b] = -self.fft_im[b];
        }

        fft(&mut self.fft_re, &mut self.fft_im, true);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        for (i, (dst, &re)) in output[..BLOCK_SIZE]
            .iter_mut()
            .zip(&self.fft_re[BLOCK_SIZE..FFT_SIZE])
            .enumerate()
        {
            let gain = gain_start + gain_step * (i as f32);
            *dst = re * IFFT_SCALE * gain;
        }
    }
}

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

/// Returns whether half-open byte ranges `[a_start, a_end)` and `[b_start, b_end)` overlap.
fn ranges_overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start < b_end && b_start < a_end
}

pub struct Stream {
    dsp: *mut Dsp,
    id: u32,
    frames: u32,
    channels: u32,
    /// Read by title threads; `submitted` written by submitting thread, `result`
    /// and `completed` written atomically by whichever thread runs the command.
    status: Box<Status>,
    /// Whether this stream has an active mono convolver.
    has_convolution: bool,
    /// Commands run on worker threads ([`asynchronous`]: convolved streams).
    asynchronous: bool,
    /// Commands submitted to worker threads and not yet completed.
    in_flight: AtomicU32,
    /// Active output byte ranges `(ticket, start, end)` for in-flight async
    /// jobs on this stream (checked on overruns to prevent in-place aliasing).
    active_outputs: Mutex<Vec<(u32, usize, usize)>>,
    /// Protected by per-stream worker sharding in FIFO order.
    convolution: Mutex<Option<ConvolutionState>>,
    /// Reusable input copy scratch buffers.
    spare: Mutex<Vec<Vec<f32>>>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

struct Job {
    stream: *const Stream,
    /// Copied input block (`None` when disabled or non-convolved silence).
    input: Option<Vec<f32>>,
    gains: [f32; 2],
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
            if larp_loader::is_exiting() || larp_gpu::pipeline::exiting() {
                senders.push(Mutex::new(None));
                continue;
            }
            let (tx, rx) = sync_channel::<Job>(queue_capacity);
            match std::thread::Builder::new()
                .name(format!("larp-dsp-{i}"))
                .spawn(move || {
                    raise_priority();
                    while let Ok(job) = rx.recv() {
                        run_job(job);
                    }
                })
            {
                Ok(handle) => {
                    senders.push(Mutex::new(Some(tx)));
                    handles.push(handle);
                }
                Err(e) => {
                    tracing::warn!(error = %e, worker = i, "audio DSP: worker thread not started");
                    senders.push(Mutex::new(None));
                }
            }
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

/// Process-wide DSP worker pool stored in a `OnceLock` so `ExitProcess` never
/// blocks on a thread join under the Windows loader lock.
fn workers() -> &'static WorkerPool {
    static WORKERS: OnceLock<WorkerPool> = OnceLock::new();
    WORKERS.get_or_init(|| WorkerPool::new(threads(), WORKER_QUEUE_CAPACITY))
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
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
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
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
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
    let convolution = ConvolutionState::from_desc(desc);
    let has_convolution = convolution.is_some();
    let id = NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed);
    let samples = (desc.frames * desc.channels) as usize;
    let spare = if has_convolution {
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
        has_convolution,
        asynchronous: has_convolution && asynchronous(),
        in_flight: AtomicU32::new(0),
        active_outputs: Mutex::new(Vec::new()),
        convolution: Mutex::new(convolution),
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
    // SAFETY: made by `XDspActivate`; waits for any worker jobs before drop.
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
    // SAFETY: made by `XDspActivate`; deactivated once, no commands remain in flight.
    let stream = unsafe { Box::from_raw(stream) };
    if stream.has_convolution {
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

/// Processes one block and publishes completion: mono 1024-sample convolution
/// runs on worker threads when enabled; unsupported/disabled modes write silence.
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
    let input = if s.has_convolution && convolve_on() && !command.output.is_null() && !command.input.is_null() {
        // Fast path: skip wait when no async job is in flight. On an overrun,
        // wait if `command.input` overlaps an active worker output buffer.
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
        // SAFETY: title input holds `samples` floats and does not alias any
        // active worker output buffer; copy into scratch for safe async/in-place use.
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
    let gain_scale = dsp_gain();
    let job = Job {
        stream: s,
        input,
        gains: command.gains.map(|g| g * gain_scale),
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
/// `Release` store on `status.completed`.
fn run_job(job: Job) {
    let Job {
        stream,
        input,
        gains,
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
                let mut guard = s.convolution.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(conv) = guard.as_mut() {
                    // SAFETY: the title's output buffer holds one block of the stream.
                    let out = unsafe { std::slice::from_raw_parts_mut(output, samples) };
                    conv.process(inp, out, gains);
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

    fn make_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
        StreamDesc {
            kind,
            options: 0,
            frames,
            channels,
            ir_floats: ir.len() as u32,
            ir: if ir.is_empty() {
                std::ptr::null()
            } else {
                ir.as_ptr()
            },
        }
    }

    #[test]
    fn convolution_bin_scale_and_gain_ramp() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&input, &mut output, [0.25, 0.75]);

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                    * IFFT_SCALE
                    * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: got {sample}, expected {expected}"
            );
        }
    }

    #[test]
    fn ir_sentinel_skips_final_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE] = f32::from_bits(IR_SENTINEL);
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("1 valid partition remains");
        assert_eq!(conv.num_partitions, 1);

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        let mut only_sentinel = vec![0.0f32; FFT_SIZE];
        only_sentinel[0] = f32::from_bits(IR_SENTINEL);
        let empty_desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &only_sentinel);
        assert!(ConvolutionState::from_desc(&empty_desc).is_none());
    }

    #[test]
    fn spectrum_ring_delays_by_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("2-partition convolution");

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos() * IFFT_SCALE;
            assert!(
                (sample - expected).abs() < 1e-5,
                "delayed sample {i}: got {sample}, expected {expected}"
            );
        }

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        for (kind, channels) in [(CONVOLUTION, 2), (2, 1)] {
            let desc = make_desc(kind, BLOCK_SIZE as u32, channels, &[]);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(
                XDspActivate(dsp, &desc, &mut status_ptr, &mut stream),
                S_OK
            );
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = BLOCK_SIZE * channels as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output.iter().all(|&s| s == 0.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted.load(Ordering::Acquire), 1);
            assert_eq!(status.completed.load(Ordering::Acquire), 1);
            assert_eq!(status.result.load(Ordering::Relaxed), S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn ifft_scale_and_env_parsers_prevent_clipping_and_parse_overrides() {
        assert!((IFFT_SCALE - (1.0 / FFT_SIZE as f32)).abs() < 1e-12);
        assert!(async_enabled_from(None, None));
        assert!(!async_enabled_from(Some("0"), None));
        assert!(!async_enabled_from(None, Some(" 0 ")));
        assert!(convolve_enabled_from(None));
        assert!(!convolve_enabled_from(Some("0")));
        assert!(!convolve_enabled_from(Some("off")));
        assert!(!convolve_enabled_from(Some(" FALSE ")));
        assert_eq!(gain_from(None), 1.0);
        assert_eq!(gain_from(Some("0.5")), 0.5);
        assert_eq!(gain_from(Some("9.0")), 4.0);
        assert_eq!(gain_from(Some("-2.0")), 0.0);
        assert_eq!(gain_from(Some("NaN")), 1.0);
    }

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
        let mut time_ir = vec![0.0f32; FFT_SIZE];
        time_ir[2 * 4] = 1.0;
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &time_ir);
        let blocks = 24;
        let mut outputs = Vec::new();
        for on_threads in [false, true] {
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            // SAFETY: freshly activated stream, before any shared borrow.
            unsafe { (*stream).asynchronous = on_threads };
            let mut all = Vec::new();
            for b in 0..blocks {
                let mut block: Vec<f32> = (0..BLOCK_SIZE)
                    .map(|i| ((i + 13 * b) * 7919 % 211) as f32 / 211.0 - 0.5)
                    .collect();
                let command = Command {
                    gains: [((b % 3) + 1) as f32 / 3.0, 0.85],
                    input: block.as_ptr(),
                    output: block.as_mut_ptr(),
                    reserved: 0,
                };
                let mut ticket = 0;
                assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
                assert_eq!(ticket, b as u32 + 1);
                let since = std::time::Instant::now();
                // SAFETY: `Acquire` pairs with worker's `Release` store on `completed`.
                while unsafe { (*status).completed.load(Ordering::Acquire) } != ticket {
                    assert!(since.elapsed().as_secs() < 10, "block {b} never completed");
                    std::thread::yield_now();
                }
                let res = unsafe { (*status).result.load(Ordering::Relaxed) };
                assert_eq!(res, S_OK);
                all.extend_from_slice(&block);
            }
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert!(all.iter().any(|v| v.abs() > 1e-5), "expected non-silent output");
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
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 0.5;
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        // SAFETY: freshly activated stream, mutated before any shared borrow.
        unsafe { (*stream).asynchronous = true };
        // SAFETY: freshly activated stream.
        let s = unsafe { &*stream };
        let pool = WorkerPool::new(2, 8);
        let mut out = vec![0.0f32; BLOCK_SIZE];
        s.in_flight.fetch_add(1, Ordering::AcqRel);
        let job = Job {
            stream: s,
            input: Some(vec![1.0f32; BLOCK_SIZE]),
            gains: [1.0, 1.0],
            output: out.as_mut_ptr(),
            ticket: 1,
        };
        assert!(pool.submit(s.id as usize, job).is_ok());
        pool.shutdown();

        // SAFETY: `pool.shutdown()` joined all workers.
        assert_eq!(unsafe { (*status).completed.load(Ordering::Acquire) }, 1);
        assert_eq!(s.in_flight.load(Ordering::Acquire), 0);

        s.in_flight.fetch_add(1, Ordering::AcqRel);
        let fallback_job = Job {
            stream: s,
            input: Some(vec![1.0f32; BLOCK_SIZE]),
            gains: [1.0, 1.0],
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
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 0.5;
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let input1: Vec<f32> = (0..BLOCK_SIZE).map(|i| ((i % 11) as f32 - 5.0) / 10.0).collect();

        let mut expected_buf = vec![0.0f32; BLOCK_SIZE];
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

        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        // SAFETY: freshly activated stream, before any shared borrow.
        unsafe { (*stream).asynchronous = true };
        // SAFETY: valid activated stream.
        let s = unsafe { &*stream };

        let mut buf = vec![0.0f32; BLOCK_SIZE];
        let disjoint_in = vec![0.25f32; BLOCK_SIZE];
        let mut disjoint_out = vec![0.0f32; BLOCK_SIZE];

        let guard = s.convolution.lock().unwrap();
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

        drop(guard);
        let since = std::time::Instant::now();
        while unsafe { (*status).completed.load(Ordering::Acquire) } != t_disjoint {
            assert!(since.elapsed().as_secs() < 5, "disjoint block never completed");
            std::thread::yield_now();
        }
        assert_eq!(XDspDeactivate(stream), S_OK);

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
            let _g = s2.convolution.lock().unwrap();
            ready_worker.wait();
            std::thread::sleep(std::time::Duration::from_millis(30));
        });
        ready.wait();

        let mut async_buf = vec![0.0f32; BLOCK_SIZE];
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

    #[test]
    fn fft_roundtrip_and_multi_partition_wrap_match_reference() {
        let mut re = [0.0f32; FFT_SIZE];
        let mut im = [0.0f32; FFT_SIZE];
        let orig_re: [f32; FFT_SIZE] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let orig_im: [f32; FFT_SIZE] = std::array::from_fn(|i| ((i * 11) as f32 * 0.019).cos() * 0.5);
        re.copy_from_slice(&orig_re);
        im.copy_from_slice(&orig_im);

        fft(&mut re, &mut im, false);
        fft(&mut re, &mut im, true);
        let inv_n = 1.0 / (FFT_SIZE as f32);
        for i in 0..FFT_SIZE {
            let err_re = (re[i] * inv_n - orig_re[i]).abs();
            let err_im = (im[i] * inv_n - orig_im[i]).abs();
            assert!(err_re < 1e-4 && err_im < 1e-4, "roundtrip mismatch at {i}: {err_re}, {err_im}");
        }

        // 3 partitions: process 5 blocks so ring_head wraps completely twice and exercises split_at.
        let partitions = 3usize;
        let ir: Vec<f32> = (0..partitions * FFT_SIZE)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.002)
            .collect();
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("3-partition convolution");

        let mut ref_ring_re = vec![0.0f32; partitions * HALF_BINS];
        let mut ref_ring_im = vec![0.0f32; partitions * HALF_BINS];
        for step in 0..5usize {
            let input: Vec<f32> = (0..BLOCK_SIZE)
                .map(|i| (((step * BLOCK_SIZE + i) as f32) * 0.07).sin() * 0.5)
                .collect();
            let mut got = vec![0.0f32; BLOCK_SIZE];
            conv.process(&input, &mut got, [0.5, 1.0]);

            let mut x_re = [0.0f32; FFT_SIZE];
            let mut x_im = [0.0f32; FFT_SIZE];
            x_re[..BLOCK_SIZE].copy_from_slice(&input);
            fft(&mut x_re, &mut x_im, false);
            let head = step % partitions;
            ref_ring_re[head * HALF_BINS..(head + 1) * HALF_BINS].copy_from_slice(&x_re[..HALF_BINS]);
            ref_ring_im[head * HALF_BINS..(head + 1) * HALF_BINS].copy_from_slice(&x_im[..HALF_BINS]);

            x_re.fill(0.0);
            x_im.fill(0.0);
            for k in 0..partitions {
                let slot = (head + partitions - k) % partitions;
                for b in 0..HALF_BINS {
                    let xr = ref_ring_re[slot * HALF_BINS + b];
                    let xi = ref_ring_im[slot * HALF_BINS + b];
                    let ir_re = ir[k * FFT_SIZE + 2 * b];
                    let ir_im = ir[k * FFT_SIZE + 2 * b + 1];
                    x_re[b] += xr * ir_re - xi * ir_im;
                    x_im[b] += xr * ir_im + xi * ir_re;
                }
            }
            for b in 1..HALF_BINS {
                x_re[FFT_SIZE - b] = x_re[b];
                x_im[FFT_SIZE - b] = -x_im[b];
            }
            fft(&mut x_re, &mut x_im, true);
            for i in 0..BLOCK_SIZE {
                let gain = 0.5 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
                let expected = x_re[BLOCK_SIZE + i] * IFFT_SCALE * gain;
                assert!(
                    (got[i] - expected).abs() < 1e-4,
                    "step {step} sample {i}: got {}, expected {expected}",
                    got[i]
                );
            }
        }
    }
}
