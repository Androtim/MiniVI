//! Bounded card fence wait helpers (ported from `larpcity/larp@11d75f2a`).
//!
//! Polls `WaitForSingleObject` in 1-second slices and checks
//! `GetDeviceRemovedReason` so both release and diagnostics builds detect GPU
//! device removal promptly and never hang indefinitely on `INFINITE`.

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::WaitForSingleObject;

use super::{fail, host};
#[cfg(feature = "diagnostics")]
use super::unfinished_flights;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WaitSlice {
    Signaled,
    TimedOut,
    Failed(u32),
}

impl WaitSlice {
    pub(super) fn from_win32(status: windows::Win32::Foundation::WAIT_EVENT) -> Self {
        use windows::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
        if status == WAIT_OBJECT_0 {
            Self::Signaled
        } else if status == WAIT_TIMEOUT {
            Self::TimedOut
        } else {
            Self::Failed(status.0)
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum CardWaitOutcome {
    Signaled,
    DeviceRemoved,
    LongWait,
    WaitFailed(u32),
}

fn wait_card_bounded(
    max_slices: u32,
    mut wait_slice: impl FnMut(u32) -> WaitSlice,
    mut is_device_removed: impl FnMut() -> bool,
) -> CardWaitOutcome {
    for slice in 0..max_slices {
        match wait_slice(slice) {
            WaitSlice::Signaled => return CardWaitOutcome::Signaled,
            WaitSlice::Failed(code) => {
                if is_device_removed() {
                    return CardWaitOutcome::DeviceRemoved;
                }
                return CardWaitOutcome::WaitFailed(code);
            }
            WaitSlice::TimedOut => {
                if is_device_removed() {
                    return CardWaitOutcome::DeviceRemoved;
                }
            }
        }
    }
    CardWaitOutcome::LongWait
}

pub(super) fn wait_long(event: HANDLE, what: &str) {
    loop {
        match wait_card_bounded(
            60,
            // SAFETY: an event of ours.
            |_| WaitSlice::from_win32(unsafe { WaitForSingleObject(event, 1_000) }),
            // SAFETY: a plain query on a live device.
            || host().is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err()),
        ) {
            CardWaitOutcome::Signaled => return,
            CardWaitOutcome::DeviceRemoved => {
                fail(format_args!("host GPU device removed while {what} waited for the card"));
            }
            CardWaitOutcome::WaitFailed(code) => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                fail(format_args!(
                    "WaitForSingleObject failed (status {code:#x}) while {what} waited for the card"
                ));
            }
            CardWaitOutcome::LongWait => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                tracing::warn!(what, "card wait: still not ended after another 60 s");
            }
        }
    }
}

pub(super) fn wait_card(event: HANDLE, what: &'static str) {
    let _noted = crate::stall::doing(crate::stall::Doing::CardWait, 0);
    let started = std::time::Instant::now();
    let mut warned = false;
    loop {
        let outcome = wait_card_bounded(
            60,
            |slice| {
                // SAFETY: an event of ours.
                let res = WaitSlice::from_win32(unsafe { WaitForSingleObject(event, 1_000) });
                if res == WaitSlice::TimedOut && slice == 9 && !warned {
                    warned = true;
                    tracing::warn!(what, "card wait: not ended after 10 s");
                    #[cfg(feature = "diagnostics")]
                    unfinished_flights();
                }
                res
            },
            || {
                // SAFETY: a plain query.
                host().is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err())
            },
        );
        match outcome {
            CardWaitOutcome::Signaled => {
                if warned {
                    tracing::warn!(what, ms = started.elapsed().as_millis() as u64, "card wait: ended after all");
                }
                return;
            }
            CardWaitOutcome::DeviceRemoved => {
                fail(format_args!("host GPU device removed while {what} waited for the card"));
            }
            CardWaitOutcome::WaitFailed(code) => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                fail(format_args!(
                    "WaitForSingleObject failed (status {code:#x}) while {what} waited for the card"
                ));
            }
            CardWaitOutcome::LongWait => {
                #[cfg(feature = "diagnostics")]
                unfinished_flights();
                tracing::warn!(
                    what,
                    secs = started.elapsed().as_secs(),
                    "card wait: still not ended; the device is still present, waiting on"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CardWaitOutcome, WaitSlice, wait_card_bounded};
    use crate::host::{SCRATCH_FIRST, scratch_span};

    #[test]
    fn signals_without_checking_device_removal() {
        let mut removed_checks = 0;
        let out = wait_card_bounded(
            60,
            |_| WaitSlice::Signaled,
            || {
                removed_checks += 1;
                false
            },
        );
        assert_eq!(out, CardWaitOutcome::Signaled);
        assert_eq!(removed_checks, 0);
    }

    #[test]
    fn stops_promptly_when_device_is_removed() {
        let slices = std::cell::Cell::new(0u32);
        let out = wait_card_bounded(
            60,
            |_| {
                slices.set(slices.get() + 1);
                WaitSlice::TimedOut
            },
            || slices.get() >= 3,
        );
        assert_eq!(out, CardWaitOutcome::DeviceRemoved);
        assert_eq!(slices.get(), 3);
    }

    #[test]
    fn reports_long_wait_on_live_device_without_killing_the_run() {
        let mut slices = 0;
        let out = wait_card_bounded(
            5,
            |_| {
                slices += 1;
                WaitSlice::TimedOut
            },
            || false,
        );
        assert_eq!(out, CardWaitOutcome::LongWait);
        assert_eq!(slices, 5);
    }

    #[test]
    fn wait_failed_is_never_reported_as_signaled() {
        use windows::Win32::Foundation::{WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
        assert_eq!(WaitSlice::from_win32(WAIT_OBJECT_0), WaitSlice::Signaled);
        assert_eq!(WaitSlice::from_win32(WAIT_TIMEOUT), WaitSlice::TimedOut);
        assert_eq!(WaitSlice::from_win32(WAIT_FAILED), WaitSlice::Failed(WAIT_FAILED.0));

        let out = wait_card_bounded(60, |_| WaitSlice::from_win32(WAIT_FAILED), || false);
        assert_eq!(out, CardWaitOutcome::WaitFailed(WAIT_FAILED.0));

        let out_removed = wait_card_bounded(60, |_| WaitSlice::from_win32(WAIT_FAILED), || true);
        assert_eq!(out_removed, CardWaitOutcome::DeviceRemoved);
    }

    #[test]
    fn packed_words_do_not_overlap_an_aligned_cbv_or_run_past_the_chunk() {
        let first = scratch_span::<4>(0, 4);
        let second = scratch_span::<4>(first.end, 12);
        let cbv = scratch_span::<256>(second.end, 256);
        assert_eq!((first, second, cbv.clone()), (0..4, 4..16, 256..512));
        assert_eq!(scratch_span::<4>(cbv.end, 4), 512..516);
        assert_eq!(scratch_span::<4>(SCRATCH_FIRST - 4, 4).end, SCRATCH_FIRST);
        assert!(scratch_span::<256>(SCRATCH_FIRST - 4, 256).end > SCRATCH_FIRST);
    }
}
