//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image().and_then(|base| caller.checked_sub(base)).unwrap_or(0);
    if (1..=2).contains(&ms) {
        pacer();
    }
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || unsafe { windows_sys::Win32::System::Threading::Sleep(ms) });
}

thread_local! {
    /// This thread's sleeps of 1..=2 ms so far, and its processor time
    /// and the clock at the 100th.
    static SHORT: std::cell::Cell<(u32, u64, Option<std::time::Instant>)> =
        const { std::cell::Cell::new((0, 0, None)) };
}

/// The threads [`pacer`] has put in the sound class.
static PACERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The title paces its sound with threads that sleep 1 and 2 ms, over and
/// over, and signal the mixer between: clocks, not workers. Left at normal
/// priority beside a dozen of its own at the highest, on a PC whose cores are
/// all busy their signal came 9 to 25 ms late about once a picture frame,
/// and the sound broke up with it. A thread that has
/// slept 1 or 2 ms 600 times and worked under 30 % of the time between its
/// 100th and 600th such sleep is taken for one of them: up to three are put
/// in Windows' class for sound threads (`LARP_SOUND_THREADS=0`: none).
fn pacer() {
    let (n, cpu, at) = SHORT.get();
    if n > 600 {
        return;
    }
    let n = n + 1;
    if n == 100 {
        SHORT.set((n, thread_cpu(), Some(std::time::Instant::now())));
        return;
    }
    SHORT.set((n, cpu, at));
    if n != 600 || !super::audio::sound_threads() {
        return;
    }
    let Some(at) = at else { return };
    let wall = (at.elapsed().as_nanos() / 100) as u64;
    let busy = thread_cpu().saturating_sub(cpu) * 100 / wall.max(1);
    let class = busy < 30
        && PACERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
        && super::audio::sound_class();
    // SAFETY: the current thread's id.
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    tracing::info!(
        thread,
        busy_percent = busy,
        class,
        "a thread of the title sleeps 1 and 2 ms over and over (sound class if `class`)"
    );
}

/// The calling thread's processor time, in 100 ns.
fn thread_cpu() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut made, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: the current thread's pseudo-handle and outputs of the right kind.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut made, &mut ended, &mut kernel, &mut user) };
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    ticks(kernel) + ticks(user)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![hle_export!(Sleep)],
    }
}
