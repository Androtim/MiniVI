//! XTaskQueue and XAsync: the runtime's callback queues and async-call
//! blocks, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! As documented for the public API: a queue has a work port and a
//! completion port, each dispatched manually (the title calls dispatch),
//! on a thread pool, serialised on one thread, or immediately on the
//! submitting thread. A null queue handle means the process queue. An
//! async block's system area holds its status and result size, so both
//! stay readable after our state for the call is gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// The task-queue provider; it is also the interface id titles ask for.
pub const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const WORK: u32 = 0;
const COMPLETION: u32 = 1;
const INFINITE: u32 = u32::MAX;

type Callback = extern "system" fn(*mut c_void, bool);
type MonitorCallback = extern "system" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "system" fn(*mut c_void);
type CompletionRoutine = extern "system" fn(*mut AsyncBlock);
type Provider = extern "system" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

/// A queued callback (either a task-queue callback or an async completion routine).
#[derive(Clone, Copy)]
enum TaskCallback {
    Queue(Callback),
    Completion(CompletionRoutine),
}

/// A title callback and its context (addresses, so tasks can cross threads).
#[derive(Clone, Copy)]
struct Task {
    context: usize,
    callback: TaskCallback,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: TaskCallback::Queue(callback),
        }
    }

    fn completion(block: *mut AsyncBlock, routine: CompletionRoutine) -> Task {
        Task {
            context: block as usize,
            callback: TaskCallback::Completion(routine),
        }
    }

    fn run(self, canceled: bool) {
        match self.callback {
            TaskCallback::Queue(callback) => callback(self.context as *mut c_void, canceled),
            TaskCallback::Completion(routine) => routine(self.context as *mut AsyncBlock),
        }
    }
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<Task>>,
    ready: Condvar,
}

fn shutting_down() -> bool {
    larp_loader::is_exiting() || larp_gpu::pipeline::exiting()
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized && !shutting_down() {
            // The worker ends once it holds the last reference (every queue
            // using the port is closed) and nothing is left to run.
            let worker = port.clone();
            if let Err(e) = std::thread::Builder::new()
                .name("xasync: serialized port".into())
                .spawn(move || {
                    larp_tracy::thread_name("xasync: serialized port");
                    super::placement::title_thread();
                    loop {
                        match worker.take(1000, || false) {
                            Some(task) => task.run(false),
                            None if Arc::strong_count(&worker) == 1 => break,
                            None => {}
                        }
                    }
                })
            {
                tracing::warn!(error = %e, "xasync: serialized port thread not started");
            }
        }
        port
    }

    fn submit(&self, task: Task) {
        match self.mode {
            Mode::Immediate => task.run(false),
            Mode::ThreadPool => POOL.submit(task),
            Mode::Manual | Mode::Serialized => {
                lock(&self.tasks).push_back(task);
                self.ready.notify_one();
            }
        }
    }

    /// The next queued task, waiting up to `timeout_ms`, or until `ended`
    /// (checked whenever the port is woken) says no task will come.
    fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<Task> {
        let waiting = |t: &mut VecDeque<Task>| t.is_empty() && !ended();
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, waiting)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, waiting)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        tasks.pop_front()
    }
}

/// The thread pool behind thread-pool ports: idle workers are reused, and a
/// new one starts whenever more tasks wait than workers idle and spawning, so a
/// callback that blocks on another never starves it. Workers stay for reuse.
struct PoolState {
    tasks: VecDeque<Task>,
    idle: usize,
    spawning: usize,
}

struct Pool {
    state: Mutex<PoolState>,
    ready: Condvar,
}

static POOL: Pool = Pool {
    state: Mutex::new(PoolState {
        tasks: VecDeque::new(),
        idle: 0,
        spawning: 0,
    }),
    ready: Condvar::new(),
};

impl Pool {
    fn submit(&'static self, task: Task) {
        if shutting_down() {
            return;
        }
        let mut state = lock(&self.state);
        state.tasks.push_back(task);
        if state.tasks.len() > state.idle + state.spawning {
            state.spawning += 1;
            drop(state);
            if let Err(e) = std::thread::Builder::new()
                .name("xasync: worker".into())
                .spawn(move || {
                    larp_tracy::thread_name("xasync: worker");
                    super::placement::title_thread();
                    self.work(true)
                })
            {
                let mut state = lock(&self.state);
                state.spawning -= 1;
                self.ready.notify_one();
                drop(state);
                tracing::warn!(error = %e, "xasync: worker thread not started");
            }
        } else {
            self.ready.notify_one();
        }
    }

    fn work(&self, mut fresh: bool) {
        let mut state = lock(&self.state);
        if fresh {
            state.spawning -= 1;
            fresh = false;
        }
        let _ = fresh;
        loop {
            while state.tasks.is_empty() {
                state.idle += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.idle -= 1;
            }
            let task = state.tasks.pop_front();
            drop(state);
            if let Some(task) = task {
                task.run(false);
            }
            state = lock(&self.state);
        }
    }
}

struct DelayedTask {
    due: Instant,
    seq: u64,
    queue: Arc<Queue>,
    port: u32,
    task: Task,
}

impl PartialEq for DelayedTask {
    fn eq(&self, other: &Self) -> bool {
        self.due == other.due && self.seq == other.seq
    }
}

impl Eq for DelayedTask {}

impl PartialOrd for DelayedTask {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DelayedTask {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.due.cmp(&other.due).then_with(|| self.seq.cmp(&other.seq))
    }
}

struct TimerState {
    heap: BinaryHeap<Reverse<DelayedTask>>,
    next_seq: u64,
    thread_started: bool,
}

/// Shared timer thread servicing delayed queue submissions without spawning
/// one OS thread per delayed task.
struct Timer {
    state: Mutex<TimerState>,
    changed: Condvar,
}

static TIMER: Timer = Timer {
    state: Mutex::new(TimerState {
        heap: BinaryHeap::new(),
        next_seq: 0,
        thread_started: false,
    }),
    changed: Condvar::new(),
};

impl Timer {
    fn schedule(&'static self, due: Instant, queue: Arc<Queue>, port: u32, task: Task) -> bool {
        self.schedule_with(due, queue, port, task, || {
            std::thread::Builder::new()
                .name("xasync: timer".into())
                .spawn(move || {
                    larp_tracy::thread_name("xasync: timer");
                    super::placement::title_thread();
                    self.run();
                })
                .map(|_| ())
        })
    }

    fn schedule_with(
        &'static self,
        due: Instant,
        queue: Arc<Queue>,
        port: u32,
        task: Task,
        spawn: impl FnOnce() -> std::io::Result<()>,
    ) -> bool {
        let mut state = lock(&self.state);
        if queue.terminated.load(Ordering::Acquire) {
            return false;
        }
        let seq = state.next_seq;
        state.next_seq += 1;
        state.heap.push(Reverse(DelayedTask {
            due,
            seq,
            queue,
            port,
            task,
        }));
        let is_earliest = state.heap.peek().is_some_and(|top| top.0.seq == seq);
        if !state.thread_started {
            state.thread_started = true;
            drop(state);
            if let Err(e) = spawn() {
                let mut state = lock(&self.state);
                state.heap.retain(|Reverse(item)| item.seq != seq);
                state.thread_started = false;
                tracing::warn!(error = %e, "xasync: delayed timer thread not started");
                return false;
            }
            return true;
        }
        if is_earliest {
            self.changed.notify_one();
        }
        true
    }

    fn cancel(&self, queue: &Arc<Queue>) -> Vec<Task> {
        let mut state = lock(&self.state);
        if state.heap.is_empty() {
            return Vec::new();
        }
        let mut canceled = Vec::new();
        let old = std::mem::take(&mut state.heap);
        for Reverse(item) in old {
            if Arc::ptr_eq(&item.queue, queue) {
                canceled.push(item.task);
            } else {
                state.heap.push(Reverse(item));
            }
        }
        canceled
    }

    fn run(&'static self) {
        loop {
            let due_task = {
                let mut state = lock(&self.state);
                loop {
                    let Some(Reverse(top)) = state.heap.peek() else {
                        if shutting_down() {
                            state.thread_started = false;
                            return;
                        }
                        state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
                        continue;
                    };
                    let now = Instant::now();
                    if top.due <= now {
                        break state.heap.pop().map(|Reverse(t)| t);
                    }
                    let wait_for = top.due.saturating_duration_since(now);
                    (state, _) = self
                        .changed
                        .wait_timeout(state, wait_for)
                        .unwrap_or_else(|e| e.into_inner());
                    break None;
                }
            };
            if let Some(item) = due_task {
                if item.queue.terminated.load(Ordering::Acquire) {
                    item.task.run(true);
                } else {
                    item.queue.deliver(item.port, item.task);
                }
            }
        }
    }
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<(u64, usize, usize)>>,
    terminated: AtomicBool,
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            terminated: AtomicBool::new(false),
        })
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        if delay_ms == 0 {
            self.deliver(port, task);
        } else if !shutting_down() {
            let Some(due) = Instant::now().checked_add(Duration::from_millis(delay_ms.into())) else {
                return E_INVALIDARG;
            };
            if !TIMER.schedule(due, self.clone(), port, task) {
                return E_ABORT;
            }
        } else {
            return E_ABORT;
        }
        S_OK
    }

    fn deliver(self: &Arc<Self>, port: u32, task: Task) {
        self.ports[port as usize].submit(task);
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        for (_, context, callback) in monitors {
            // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
            callback(context as *mut c_void, Arc::as_ptr(self), port);
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// A new reference to the queue behind `handle` (null: the process queue).
fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    // SAFETY: a handle we returned, which the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

pub fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(work), Port::new(completion)]);
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

/// A port handle points at the port, which its queue keeps alive.
pub fn XTaskQueueGetPort(handle: *const Queue, port: u32, out: *mut *const c_void) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::as_ptr(&queue.ports[port as usize]).cast()) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let port = |p: *const c_void| {
        // SAFETY: a port handle from `XTaskQueueGetPort`, whose queue is open.
        unsafe {
            Arc::increment_strong_count(p.cast::<Port>());
            Arc::from_raw(p.cast::<Port>())
        }
    };
    let queue = Queue::new([port(work), port(completion)]);
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    match queue(handle) {
        Some(queue) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(Arc::into_raw(queue)) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

pub fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: a handle we returned; this drops its reference.
        unsafe { Arc::decrement_strong_count(handle) };
    }
}

/// Runs one queued callback of a manual port; false if none came in time,
/// or none can come: the queue was terminated (which ends a wait under way,
/// as a dispatcher thread's loop expects).
pub fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let Some(queue) = queue(handle) else {
        return false;
    };
    let Some(port) = queue.ports.get(port as usize) else {
        return false;
    };
    if port.mode != Mode::Manual {
        return false;
    }
    match port.take(timeout_ms, || queue.terminated.load(Ordering::Acquire)) {
        Some(task) => {
            task.run(false);
            true
        }
        None => false,
    }
}

pub fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (queue(handle), callback) {
        (Some(queue), Some(callback)) => queue.submit(port, delay_ms, Task::new(context, callback)),
        _ => E_INVALIDARG,
    }
}

/// Cancels what is still queued (callbacks see `canceled`), refuses new
/// work, then calls `callback`.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    _wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    queue.terminated.store(true, Ordering::Release);
    for task in TIMER.cancel(&queue) {
        task.run(true);
    }
    for port in &queue.ports {
        let pending: Vec<Task> = lock(&port.tasks).drain(..).collect();
        // Dispatches waiting on this queue end: nothing more will come.
        // (Those of other queues on the port see theirs is open and wait
        // on.) After the lock above, so none misses both flag and wake.
        port.ready.notify_all();
        for task in pending {
            task.run(true);
        }
    }
    if let Some(callback) = callback {
        callback(context);
    }
    S_OK
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

pub fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    lock(&queue.monitors).push((id, context as usize, callback as usize));
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        lock(&queue.monitors).retain(|m| m.0 != token);
    }
}

/// A new handle to the process queue, if there is one.
pub fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let found = process_queue();
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(found.clone().map_or(std::ptr::null(), Arc::into_raw)) };
    }
    found.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let new = if handle.is_null() {
        None
    } else {
        queue(handle)
    };
    *lock(&PROCESS_QUEUE) = Some(new);
}

/// An async block: what the title fills in, then the system area.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// Ours: [unused, status, result size, unused].
    pub internal: [usize; 4],
}

#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

/// One call in flight, until its result is taken or it fails.
struct Call {
    provider: Provider,
    context: usize,
    identity: usize,
    done: Mutex<bool>,
    finished: Condvar,
}

impl Call {
    fn provider(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        let data = ProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }
}

/// Calls by block address.
static CALLS: LazyLock<Mutex<HashMap<usize, Arc<Call>>>> = LazyLock::new(Default::default);

fn call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    lock(&CALLS).get(&(block as usize)).cloned()
}

/// The block's status and result-size words.
fn words(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: the title's block outlives the call; its system area is ours.
    unsafe {
        let internal = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*internal.add(1), &*internal.add(2))
    }
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    words(block).0.load(Ordering::Acquire) as u32 as i32
}

fn release(block: *mut AsyncBlock) {
    // Unlocked before the provider runs: it may call back into us.
    let removed = lock(&CALLS).remove(&(block as usize));
    if let Some(call) = removed {
        call.provider(OP_CLEANUP, block, 0, std::ptr::null_mut());
    }
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() || call(block).is_some() {
        return E_INVALIDARG;
    }
    let (status, size) = words(block);
    status.store(E_PENDING as u32 as usize, Ordering::Release);
    size.store(0, Ordering::Release);
    let call = Arc::new(Call {
        provider,
        context: context as usize,
        identity: identity as usize,
        done: Mutex::new(false),
        finished: Condvar::new(),
    });
    lock(&CALLS).insert(block as usize, call.clone());
    // A failed begin fails the call, so the completion routine still runs.
    let hr = call.provider(OP_BEGIN, block, 0, std::ptr::null_mut());
    if hr < 0 {
        XAsyncComplete(block, hr, 0);
    }
    S_OK
}

/// Queues the provider's `DoWork` on the block's work port.
pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    extern "system" fn work(block: *mut c_void, canceled: bool) {
        let block = block.cast::<AsyncBlock>();
        let Some(call) = call(block) else { return };
        let hr = if canceled {
            E_ABORT
        } else {
            call.provider(OP_DO_WORK, block, 0, std::ptr::null_mut())
        };
        if hr != E_PENDING {
            XAsyncComplete(block, hr, 0);
        }
    }
    if block.is_null() || call(block).is_none() {
        return E_INVALIDARG;
    }
    // SAFETY: a block in flight is valid.
    let handle = unsafe { (*block).queue };
    match queue(handle) {
        Some(queue) => queue.submit(WORK, delay_ms, Task::new(block.cast(), work)),
        None => E_INVALIDARG,
    }
}

/// Records the result (the first one wins), wakes waiters and queues the
/// completion routine on the block's completion port.
pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    let Some(call) = call(block) else { return };
    if result == E_PENDING {
        return;
    }
    let mut done = lock(&call.done);
    if *done {
        return;
    }
    // Read and retain before publishing: once the status is set, the title may
    // free or reuse the block and close its queue handle.
    // SAFETY: a block in flight is valid.
    let (completion_queue, routine) = unsafe {
        let routine = (*block).callback;
        let q = routine.and_then(|_| queue((*block).queue));
        (q, routine)
    };
    let (status, size) = words(block);
    if result < 0 || required_size == 0 {
        release(block);
    }
    size.store(required_size, Ordering::Release);
    status.store(result as u32 as usize, Ordering::Release);
    *done = true;
    call.finished.notify_all();
    drop(done);
    if let Some(routine) = routine {
        let task = Task::completion(block, routine);
        match completion_queue {
            Some(queue) if queue.submit(COMPLETION, 0, task) == S_OK => {}
            _ => task.run(true),
        }
    }
}

pub fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if wait && let Some(call) = call(block) {
        let done = lock(&call.done);
        drop(call.finished.wait_while(done, |d| !*d));
    }
    status(block)
}

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    // Any nonnegative completion carries a result, not just S_OK: S_FALSE
    // is a success code too and a provider may return data with it.
    if hr >= 0 {
        // SAFETY: checked non-null.
        unsafe { out.write(words(block).1.load(Ordering::Acquire)) };
    }
    hr
}

/// Asks the provider to cancel; the call fails with `E_ABORT` unless the
/// provider completed it first.
pub fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = call(block) {
        call.provider(OP_CANCEL, block, 0, std::ptr::null_mut());
        XAsyncComplete(block, E_ABORT, 0);
    }
}

/// Has the provider write the result into `buffer`, then ends the call.
pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    let size = words(block).1.load(Ordering::Acquire);
    if hr < 0 || size == 0 {
        if hr >= 0 && !used.is_null() {
            // SAFETY: checked non-null.
            unsafe { used.write(0) };
        }
        return hr;
    }
    let Some(call) = call(block) else {
        return E_ILLEGAL_METHOD_CALL;
    };
    if call.identity != identity as usize {
        return E_INVALIDARG;
    }
    if buffer_size < size || buffer.is_null() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let hr = call.provider(OP_GET_RESULT, block, buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    release(block);
    hr
}

/// Starts a call on `block` that is already over: it completes with `hr`
/// and no result data, through the block's completion port as usual.
pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

/// Like [`finished`], with the bytes `XAsyncGetResult` hands out for
/// `identity` (an error has none).
pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type Data = Result<Vec<u8>, HRESULT>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed result until cleanup frees it.
        let data = unsafe { &*data };
        let result = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(result) }),
            OP_BEGIN => {
                // SAFETY: as above. Copied out: completing may clean up.
                let (hr, len) = match unsafe { &*result } {
                    Ok(bytes) => (S_OK, bytes.len()),
                    Err(hr) => (*hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                if let Ok(bytes) = &*result {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // Refused before the call existed, so no cleanup will come.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Like [`finished_with`], but the result comes from `work`, run on a
/// thread of ours; the call stays pending until it returns (a dialog, say).
pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    type Data = Mutex<(Option<Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>>, Vec<u8>)>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed state until cleanup frees it.
        let data = unsafe { &*data };
        let state = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `pending_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(state) }),
            OP_BEGIN => {
                if shutting_down() {
                    return E_ABORT;
                }
                // SAFETY: as above; cleanup waits for completion.
                let work = unsafe { &*state }.lock().unwrap_or_else(|e| e.into_inner()).0.take();
                let (block, state) = (data.block as usize, state as usize);
                if let Err(e) = std::thread::Builder::new()
                    .name("xasync: asynchronous work".into())
                    .spawn(move || {
                        larp_tracy::thread_name("xasync: asynchronous work");
                        // (Its completion can run the title's callback on this thread.)
                        super::placement::title_thread();
                        let result = work.map_or(Err(E_ABORT), |work| work());
                        let (hr, len) = match &result {
                            Ok(bytes) => (S_OK, bytes.len()),
                            Err(hr) => (*hr, 0),
                        };
                        if let Ok(bytes) = result {
                            // SAFETY: the call is pending, so its state lives.
                            let state = unsafe { &*(state as *const Data) };
                            state.lock().unwrap_or_else(|e| e.into_inner()).1 = bytes;
                        }
                        XAsyncComplete(block as *mut AsyncBlock, hr, len);
                    })
                {
                    tracing::warn!(error = %e, "xasync: async work thread not started");
                    return E_ABORT;
                }
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let state = (*state).lock().unwrap_or_else(|e| e.into_inner());
                data.buffer
                    .cast::<u8>()
                    .copy_from(state.1.as_ptr(), state.1.len());
            },
            _ => {}
        }
        S_OK
    }
    let state: Box<Data> = Box::new(Mutex::new((Some(Box::new(work)), Vec::new())));
    let context = Box::into_raw(state);
    let hr = XAsyncBegin(block, context.cast(), identity, std::ptr::null(), Some(provider));
    if hr < 0 {
        // SAFETY: refused before the call existed; still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// The result of a call begun with [`finished_with`] for `identity`, as a
/// `T` written through `out`.
pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

/// The bytes of a value, for [`finished_with`].
pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a `Copy` value is plain data; padding bytes are never read.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

type Work = extern "system" fn(*mut AsyncBlock) -> HRESULT;

/// Runs `work` on the block's work port as an async call of its own; its
/// return value is the call's result.
pub fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                work(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work as *mut c_void,
        identity,
        std::ptr::null(),
        Some(provider),
    )
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.

pub static OBJECT: Object = Object::new("task queue", &VTABLE);

/// Its interface id is the provider's.
pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;
extern "system" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "system" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "system" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "system" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "system" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "system" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "system" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "system" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "system" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "system" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "system" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "system" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "system" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "system" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "system" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "system" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "system" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "system" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "system" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "system" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "system" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
/// The runtime's debug check that the caller is not a time-critical thread,
/// which every runtime call in a title makes first.
extern "system" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release: the object is static
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),        // 0xa0 register a wait handle
    missing::<21> as *const (),        // 0xa8 unregister it
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8 thread time-sensitivity
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_submit_spawns_second_worker_while_one_idle() {
        struct Task1Ctx {
            arrived: Mutex<usize>,
            cv: Condvar,
            t1_thread: Mutex<Option<std::thread::ThreadId>>,
            t1_done: Mutex<bool>,
            done_cv: Condvar,
        }
        struct Task2Ctx {
            shared: Arc<Task1Ctx>,
            t2_thread: Mutex<Option<std::thread::ThreadId>>,
        }

        extern "system" fn warmup(ctx: *mut c_void, _canceled: bool) {
            // SAFETY: boxed `Arc<(Mutex<bool>, Condvar)>` handed to `submit`.
            let sig = unsafe { Arc::from_raw(ctx.cast::<(Mutex<bool>, Condvar)>()) };
            *lock(&sig.0) = true;
            sig.1.notify_all();
        }
        extern "system" fn task1(ctx: *mut c_void, _canceled: bool) {
            // SAFETY: boxed `Arc<Task1Ctx>` handed to `submit`.
            let shared = unsafe { Arc::from_raw(ctx.cast::<Task1Ctx>()) };
            *lock(&shared.t1_thread) = Some(std::thread::current().id());
            let mut arrived = lock(&shared.arrived);
            *arrived += 1;
            shared.cv.notify_all();
            let (guard, timeout) = shared
                .cv
                .wait_timeout_while(arrived, Duration::from_secs(3), |n| *n < 2)
                .unwrap_or_else(|e| e.into_inner());
            drop(guard);
            assert!(!timeout.timed_out(), "task1 timed out waiting on task2 (deadlock)");
            *lock(&shared.t1_done) = true;
            shared.done_cv.notify_all();
        }
        extern "system" fn task2(ctx: *mut c_void, _canceled: bool) {
            // SAFETY: boxed `Arc<Task2Ctx>` handed to `submit`.
            let ctx = unsafe { Arc::from_raw(ctx.cast::<Task2Ctx>()) };
            *lock(&ctx.t2_thread) = Some(std::thread::current().id());
            let mut arrived = lock(&ctx.shared.arrived);
            *arrived += 1;
            ctx.shared.cv.notify_all();
        }

        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(PoolState {
                tasks: VecDeque::new(),
                idle: 0,
                spawning: 0,
            }),
            ready: Condvar::new(),
        }));

        // Warm up one worker and wait until it is parked idle (`idle == 1`).
        let warm_sig = Arc::new((Mutex::new(false), Condvar::new()));
        pool.submit(Task::new(Arc::into_raw(warm_sig.clone()).cast_mut().cast(), warmup));
        let done = lock(&warm_sig.0);
        let (done, res) = warm_sig
            .1
            .wait_timeout_while(done, Duration::from_secs(3), |d| !*d)
            .unwrap_or_else(|e| e.into_inner());
        assert!(*done && !res.timed_out(), "warmup task timed out");

        let deadline = Instant::now() + Duration::from_secs(2);
        while lock(&pool.state).idle != 1 {
            assert!(Instant::now() < deadline, "worker did not become idle");
            std::thread::yield_now();
        }

        let shared = Arc::new(Task1Ctx {
            arrived: Mutex::new(0),
            cv: Condvar::new(),
            t1_thread: Mutex::new(None),
            t1_done: Mutex::new(false),
            done_cv: Condvar::new(),
        });
        let ctx2 = Arc::new(Task2Ctx {
            shared: shared.clone(),
            t2_thread: Mutex::new(None),
        });

        // Submit both tasks back-to-back while `idle == 1`: task 1 blocks on task 2.
        pool.submit(Task::new(Arc::into_raw(shared.clone()).cast_mut().cast(), task1));
        pool.submit(Task::new(Arc::into_raw(ctx2.clone()).cast_mut().cast(), task2));

        let done = lock(&shared.t1_done);
        let (done, wait_res) = shared
            .done_cv
            .wait_timeout_while(done, Duration::from_secs(3), |d| !*d)
            .unwrap_or_else(|e| e.into_inner());
        assert!(*done && !wait_res.timed_out(), "pool deadlocked with 1 idle worker");

        let t1 = lock(&shared.t1_thread).expect("task1 ran");
        let t2 = lock(&ctx2.t2_thread).expect("task2 ran");
        assert_ne!(t1, t2, "task2 must run on a newly spawned 2nd worker");
    }

    #[test]
    fn timer_does_not_delay_after_idle() {
        extern "system" fn record_fire(ctx: *mut c_void, canceled: bool) {
            assert!(!canceled);
            // SAFETY: boxed `Arc<(Mutex<Option<Instant>>, Condvar)>` handed to `schedule`.
            let sig = unsafe { Arc::from_raw(ctx.cast::<(Mutex<Option<Instant>>, Condvar)>()) };
            *lock(&sig.0) = Some(Instant::now());
            sig.1.notify_all();
        }

        let timer: &'static Timer = Box::leak(Box::new(Timer {
            state: Mutex::new(TimerState {
                heap: BinaryHeap::new(),
                next_seq: 0,
                thread_started: false,
            }),
            changed: Condvar::new(),
        }));
        let q = Queue::new([Port::new(Mode::Immediate), Port::new(Mode::Immediate)]);

        // Start the timer thread with a short initial task, then let it sit idle.
        let warm = Arc::new((Mutex::new(None::<Instant>), Condvar::new()));
        assert!(timer.schedule(
            Instant::now() + Duration::from_millis(1),
            q.clone(),
            WORK,
            Task::new(Arc::into_raw(warm.clone()).cast_mut().cast(), record_fire),
        ));
        let (g, res) = warm
            .1
            .wait_timeout_while(lock(&warm.0), Duration::from_secs(2), |t| t.is_none())
            .unwrap_or_else(|e| e.into_inner());
        assert!(g.is_some() && !res.timed_out(), "warmup timer task did not fire");

        // Leave the timer thread blocked in `changed.wait` well past 80 ms (>= 80 ms)
        // so stale pre-sleep `now` would push firing past 150 ms.
        std::thread::sleep(Duration::from_millis(200));

        let sig = Arc::new((Mutex::new(None::<Instant>), Condvar::new()));
        let scheduled_at = Instant::now();
        assert!(timer.schedule(
            scheduled_at + Duration::from_millis(20),
            q,
            WORK,
            Task::new(Arc::into_raw(sig.clone()).cast_mut().cast(), record_fire),
        ));
        let (fired, res) = sig
            .1
            .wait_timeout_while(lock(&sig.0), Duration::from_secs(1), |t| t.is_none())
            .unwrap_or_else(|e| e.into_inner());
        assert!(!res.timed_out(), "delayed task timed out");
        let elapsed = fired.expect("timestamp set").saturating_duration_since(scheduled_at);
        assert!(
            elapsed < Duration::from_millis(150),
            "timer delayed by prior idle period: elapsed={elapsed:?}"
        );
    }

    #[test]
    fn timer_schedule_spawn_failure_removes_entry() {
        extern "system" fn count_run(ctx: *mut c_void, _canceled: bool) {
            // SAFETY: `&AtomicUsize` living in test stack for duration of test.
            let counter = unsafe { &*ctx.cast::<AtomicUsize>() };
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let timer: &'static Timer = Box::leak(Box::new(Timer {
            state: Mutex::new(TimerState {
                heap: BinaryHeap::new(),
                next_seq: 0,
                thread_started: false,
            }),
            changed: Condvar::new(),
        }));
        let q = Queue::new([Port::new(Mode::Immediate), Port::new(Mode::Immediate)]);
        let leaked_count = AtomicUsize::new(0);
        let ok = timer.schedule_with(
            Instant::now() + Duration::from_millis(1),
            q.clone(),
            WORK,
            Task::new((&raw const leaked_count).cast_mut().cast(), count_run),
            || Err(std::io::Error::other("injected spawn error")),
        );
        assert!(!ok);
        {
            let state = lock(&timer.state);
            assert!(state.heap.is_empty(), "aborted entry leaked in timer heap");
            assert!(!state.thread_started);
        }

        // Subsequent successful schedule must start the timer and fire only the 2nd task.
        let ran = Arc::new((Mutex::new(false), Condvar::new()));
        extern "system" fn mark_done(ctx: *mut c_void, _canceled: bool) {
            // SAFETY: boxed `Arc<(Mutex<bool>, Condvar)>` handed to `schedule`.
            let sig = unsafe { Arc::from_raw(ctx.cast::<(Mutex<bool>, Condvar)>()) };
            *lock(&sig.0) = true;
            sig.1.notify_all();
        }
        assert!(timer.schedule(
            Instant::now() + Duration::from_millis(15),
            q,
            WORK,
            Task::new(Arc::into_raw(ran.clone()).cast_mut().cast(), mark_done),
        ));
        let (done, res) = ran
            .1
            .wait_timeout_while(lock(&ran.0), Duration::from_secs(2), |d| !*d)
            .unwrap_or_else(|e| e.into_inner());
        assert!(*done && !res.timed_out());
        assert_eq!(leaked_count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn complete_call_uses_captured_callback_after_block_callback_is_cleared() {
        extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
            S_OK
        }
        extern "system" fn on_complete(block: *mut AsyncBlock) {
            // SAFETY: `context` points to `hits` for the duration of this test.
            let hits = unsafe { &*(*block).context.cast::<AtomicUsize>() };
            hits.fetch_add(1, Ordering::SeqCst);
        }

        let hits = AtomicUsize::new(0);
        let mut q: *const Queue = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: (&raw const hits).cast_mut().cast(),
            callback: Some(on_complete),
            internal: [0; 4],
        });
        assert_eq!(
            XAsyncBegin(&mut *block, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), Some(noop_provider)),
            S_OK
        );
        XAsyncComplete(&mut *block, S_OK, 0);
        assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);

        block.callback = None;
        assert!(XTaskQueueDispatch(q, COMPLETION, 0));
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        XTaskQueueCloseHandle(q);
    }
}
