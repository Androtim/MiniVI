#[cfg(test)]
mod presenter_window_proc_tests {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::super::{
        HWND, LPARAM, LRESULT, SC_KEYMENU, SC_RESTORE, SHOWN_IN, WM_LBUTTONDOWN, WM_MOUSEMOVE,
        WM_SYSCHAR, WM_SYSCOMMAND, WM_SYSKEYDOWN, WPARAM, WindowMessageHandler,
        dispatch_presenter_message, handle_presenter_window_proc, on_presenter_message,
        window_proc,
    };

    static PRESENTER_TEST_LOCK: Mutex<()> = Mutex::new(());
    static RECORDED: Mutex<Vec<(usize, u32, usize, isize)>> = Mutex::new(Vec::new());

    fn test_handler(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> bool {
        RECORDED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((hwnd as usize, message, wparam, lparam));
        message == WM_LBUTTONDOWN
    }

    struct RestoreGuard {
        prev_handler: Option<WindowMessageHandler>,
        prev_shown_in: usize,
    }

    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            let _ = on_presenter_message(self.prev_handler);
            SHOWN_IN.store(self.prev_shown_in, Ordering::Release);
            RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    #[test]
    fn presenter_window_proc_routes_messages_to_registered_handler() {
        let _lock = PRESENTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_shown_in = SHOWN_IN.load(Ordering::Acquire);
        let prev_handler = on_presenter_message(None);
        let _restore = RestoreGuard {
            prev_handler,
            prev_shown_in,
        };
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();

        let fake_hwnd = 0x5050usize as *mut c_void;

        // With no handler installed, messages pass through unconsumed.
        assert!(!dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 1, 2));
        assert!(!handle_presenter_window_proc(fake_hwnd, WM_LBUTTONDOWN, 1, 2));

        // Install handler and verify previous was None.
        assert!(on_presenter_message(Some(test_handler)).is_none());

        // Consumed message returns true / LRESULT(0) without touching DefWindowProcW.
        assert!(dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 0x11, 0x22));
        assert_eq!(
            window_proc(HWND(fake_hwnd), WM_LBUTTONDOWN, WPARAM(0x33), LPARAM(0x44)),
            LRESULT(0)
        );

        // Unconsumed message passes through (returns false).
        assert!(!handle_presenter_window_proc(fake_hwnd, WM_MOUSEMOVE, 0x55, 0x66));

        assert_eq!(
            *RECORDED.lock().unwrap_or_else(|e| e.into_inner()),
            vec![
                (0x5050, WM_LBUTTONDOWN, 0x11, 0x22),
                (0x5050, WM_LBUTTONDOWN, 0x33, 0x44),
                (0x5050, WM_MOUSEMOVE, 0x55, 0x66),
            ]
        );
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();

        // SC_KEYMENU (including low-nibble modifiers) is suppressed before reaching the handler,
        // while other WM_SYSCOMMAND codes still reach the handler.
        assert_eq!(
            window_proc(
                HWND(fake_hwnd),
                WM_SYSCOMMAND,
                WPARAM(SC_KEYMENU as usize | 0x0003),
                LPARAM(0),
            ),
            LRESULT(0)
        );
        assert!(RECORDED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        assert!(!handle_presenter_window_proc(
            fake_hwnd,
            WM_SYSCOMMAND,
            SC_RESTORE as usize,
            0,
        ));
        assert_eq!(
            *RECORDED.lock().unwrap_or_else(|e| e.into_inner()),
            vec![(0x5050, WM_SYSCOMMAND, SC_RESTORE as usize, 0)]
        );
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();

        // Alt+Enter on SHOWN_IN takes precedence over the presenter handler,
        // while F10 (WM_SYSKEYDOWN VK_F10) falls through to the presenter handler.
        SHOWN_IN.store(fake_hwnd as usize, Ordering::Release);
        assert_eq!(
            window_proc(
                HWND(fake_hwnd),
                WM_SYSCHAR,
                WPARAM(usize::from(b'\r')),
                LPARAM(1 << 29),
            ),
            LRESULT(0)
        );
        assert!(RECORDED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

        assert!(!handle_presenter_window_proc(
            fake_hwnd,
            WM_SYSKEYDOWN,
            0x79,
            1 << 29,
        ));
        assert_eq!(
            *RECORDED.lock().unwrap_or_else(|e| e.into_inner()),
            vec![(0x5050, WM_SYSKEYDOWN, 0x79, 1 << 29)]
        );

        // Swapping back to None returns the installed handler and stops dispatch.
        let removed = on_presenter_message(None);
        assert!(
            removed.is_some_and(|f| std::ptr::fn_addr_eq(f, test_handler as WindowMessageHandler))
        );
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        assert!(!dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 1, 2));
        assert!(RECORDED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

        // Non-repeat F12 WM_KEYDOWN queues a screenshot without consuming the message.
        let _ = crate::capture::take_screenshot_request();
        assert!(!handle_presenter_window_proc(fake_hwnd, super::WM_KEYDOWN, 0x7B, 0));
        assert!(crate::capture::take_screenshot_request());
        assert!(!handle_presenter_window_proc(fake_hwnd, super::WM_KEYDOWN, 0x7B, 1 << 30));
        assert!(!crate::capture::take_screenshot_request());
    }
}

#[cfg(test)]
mod skip_untouched_tests {
    #[test]
    fn skippable_after_steps_guards_barriers_queries_and_named_textures() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let has_barrier = AtomicBool::new(false);
        let queries = crate::query::OnList::default();
        assert!(super::skippable_after_steps_parts(&has_barrier, &queries, true));

        // Named texture prevents skipping.
        assert!(!super::skippable_after_steps_parts(&has_barrier, &queries, false));

        // Buffer/global barrier guards `skippable_after_steps` and clears on reset.
        has_barrier.store(true, Ordering::Relaxed);
        assert!(!super::skippable_after_steps_parts(&has_barrier, &queries, true));
        has_barrier.store(false, Ordering::Relaxed);
        assert!(super::skippable_after_steps_parts(&has_barrier, &queries, true));

        // Occlusion query activity guards `skippable_after_steps` and clears on query reset.
        queries.mark_touched_for_test();
        assert!(!super::skippable_after_steps_parts(&has_barrier, &queries, true));
        queries.reset_for_test();
        assert!(super::skippable_after_steps_parts(&has_barrier, &queries, true));
    }

    #[test]
    fn skip_untouched_lists_flag_defaults_on_and_honors_zero_override() {
        use std::ffi::OsStr;

        if std::env::var_os("LARP_OPT_SKIP_UNTOUCHED_LISTS").is_none() {
            assert!(crate::perf_flags::opt_skip_untouched_lists());
        }
        assert!(crate::perf_flags::parse_default_on_flag(None));
        assert!(!crate::perf_flags::parse_default_on_flag(Some(OsStr::new("0"))));
        assert!(!crate::perf_flags::parse_default_on_flag(Some(OsStr::new("off"))));
        assert!(!crate::perf_flags::parse_default_on_flag(Some(OsStr::new("false"))));
    }
}

/// Whether `(vendor_id, device_id, description)` identifies a Turing or Ampere NVIDIA GPU
/// lacking Ada/Blackwell FP8 Tensor Cores.
pub(crate) fn is_pre_ada_nvidia_adapter(vendor_id: u32, device_id: u32, description: &str) -> bool {
    if vendor_id != 0x10de {
        return false;
    }
    if device_id != 0 {
        return matches!(
            device_id,
            0x1e00..=0x1fff // Turing TU102/TU104/TU106/TU117
                | 0x2000..=0x20ff // Ampere GA100/A100
                | 0x2180..=0x21ff // Turing TU116
                | 0x2200..=0x22ff // Ampere GA102
                | 0x2400..=0x25ff // Ampere GA103/GA104/GA106/GA107
        );
    }
    let upper = description.to_ascii_uppercase();
    if upper.contains("BLACKWELL")
        || upper.contains("RTX 40")
        || upper.contains("RTX 50")
        || upper.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "ADA")
    {
        return false;
    }
    upper.contains("RTX 20")
        || upper.contains("RTX 30")
        || upper.contains("TITAN RTX")
        || upper.contains("QUADRO RTX")
        || upper
            .match_indices("RTX A")
            .any(|(i, m)| upper.as_bytes().get(i + m.len()).is_some_and(u8::is_ascii_digit))
}

/// Whether `(vendor_id, device_id)` identifies an AMD RDNA 2 GPU by PCI id (RX 6000:
/// Navi 21/22/23 `0x1002:0x73a0..=0x73ef | 0x73ff`, Navi 24 `0x1002:0x7420..=0x743f`).
pub(crate) fn is_amd_rdna2_adapter(vendor_id: u32, device_id: u32) -> bool {
    vendor_id == 0x1002 && matches!(device_id, 0x73a0..=0x73ef | 0x73ff | 0x7420..=0x743f)
}

/// Whether `(vendor_id, device_id, description)` identifies an AMD RDNA 4 GPU
/// (RX 9000 / Radeon AI PRO R9000, PCI `0x1002:0x75xx` or adapter name).
pub(crate) fn is_amd_rdna4_adapter(vendor_id: u32, device_id: u32, description: &str) -> bool {
    if vendor_id != 0x1002 {
        return false;
    }
    if device_id & 0xff00 == 0x7500 {
        return true;
    }
    is_rdna4_name(description)
}

/// Matches "AMD Radeon RX 9070 XT", "RX 9060 XT", "Radeon RX9070", "Radeon AI PRO R9700".
fn is_rdna4_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    let has_num = |marker: &str, len: usize, prefix: &str| {
        up.match_indices(marker).any(|(at, m)| {
            let digits: String = up[at + m.len()..]
                .trim_start()
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            digits.len() == len && digits.starts_with(prefix)
        })
    };
    has_num("RX", 4, "90") || has_num("AI PRO R", 4, "9")
}

#[cfg(test)]
mod rdna4_detect_tests {
    use super::super::is_amd_rdna4_adapter;

    #[test]
    fn detects_rdna4_by_pci_id_and_name_without_capping_rdna2_or_rdna3() {
        // RDNA 4 PCI IDs (0x75xx) and RX 9000 / AI PRO R9000 names match.
        assert!(is_amd_rdna4_adapter(0x1002, 0x7550, "AMD Radeon RX 9070 XT"));
        assert!(is_amd_rdna4_adapter(0x1002, 0x7590, "AMD Radeon RX 9060 XT"));
        assert!(is_amd_rdna4_adapter(0x1002, 0, "Radeon RX9070"));
        assert!(is_amd_rdna4_adapter(0x1002, 0, "AMD Radeon AI PRO R9700"));
        // RDNA 2 / RDNA 3 / older AMD GPUs do not match.
        assert!(!is_amd_rdna4_adapter(0x1002, 0x73bf, "AMD Radeon RX 6900 XT"));
        assert!(!is_amd_rdna4_adapter(0x1002, 0x744c, "AMD Radeon RX 7900 XTX"));
        assert!(!is_amd_rdna4_adapter(0x1002, 0x67df, "AMD Radeon RX 580"));
        assert!(!is_amd_rdna4_adapter(0x1002, 0x164e, "AMD Radeon(TM) Graphics"));
        // Non-AMD vendors never match.
        assert!(!is_amd_rdna4_adapter(0x10de, 0x7550, "NVIDIA GeForce RTX 4090"));
    }
}

#[cfg(test)]
mod rdna2_detect_tests {
    use super::super::is_amd_rdna2_adapter;

    #[test]
    fn detects_rdna2_by_pci_id() {
        // Navi 21 / 22 / 23 / 24 (RX 6900 XT, RX 6700 XT, RX 6600, RX 6500 XT).
        assert!(is_amd_rdna2_adapter(0x1002, 0x73bf));
        assert!(is_amd_rdna2_adapter(0x1002, 0x73df));
        assert!(is_amd_rdna2_adapter(0x1002, 0x73ff));
        assert!(is_amd_rdna2_adapter(0x1002, 0x743f));
        // RDNA 1, RDNA 3, RDNA 4 and older AMD GPUs do not match.
        assert!(!is_amd_rdna2_adapter(0x1002, 0x731f)); // RX 5700 XT
        assert!(!is_amd_rdna2_adapter(0x1002, 0x73f0)); // RX 7600M XT (Navi 33 / RDNA 3)
        assert!(!is_amd_rdna2_adapter(0x1002, 0x744c)); // RX 7900 XTX
        assert!(!is_amd_rdna2_adapter(0x1002, 0x7550)); // RX 9070 XT
        assert!(!is_amd_rdna2_adapter(0x1002, 0x67df)); // RX 580
        // Non-AMD vendors never match.
        assert!(!is_amd_rdna2_adapter(0x10de, 0x73ff));
    }
}

#[cfg(test)]
mod fault_address_tests {
    use super::super::*;

    #[test]
    fn a_fault_cut_to_48_bits_reads_as_the_sign_extended_address() {
        // The B580 report in #2246: DRED lists the allocation at the full
        // address and gives the fault without its top 16 bits.
        assert_eq!(
            sign_extended_fault(0xb802_1004_0000),
            Some(0xffff_b802_1004_0000)
        );
        assert_eq!(
            sign_extended_fault(0x8000_0000_0000),
            Some(0xffff_8000_0000_0000)
        );
        assert_eq!(sign_extended_fault(0xffff_ffff_ffff), Some(u64::MAX));
    }

    #[test]
    fn other_faults_are_taken_as_they_are() {
        // Below bit 47 (NVIDIA, AMD), already sign-extended, or past
        // 48 bits without the extension: nothing to undo.
        for va in [
            0x1_2345_6000,
            0x7fff_ffff_ffff,
            0xffff_b802_1004_0000,
            0x1_8000_0000_0000,
        ] {
            assert_eq!(sign_extended_fault(va), None, "{va:#x}");
        }
    }

    #[test]
    fn the_extended_fault_lands_inside_the_source_it_was_cut_from() {
        let source = (0xffff_b802_1000_0000, 0x10_0000);
        let raw = 0xb802_1004_0000;
        assert!(fault_in(raw, source).ends_with("below its source)"));
        let va = sign_extended_fault(raw).unwrap_or(raw);
        assert_eq!(fault_in(va, source), " (fault at source +0x40000)");
    }
}

/// Deduplicates upload buffers by key and sums each unique buffer's width once.
fn dedup_buffers_by_key<T>(
    buffers: impl IntoIterator<Item = T>,
    mut key_of: impl FnMut(&T) -> usize,
    mut bytes_of: impl FnMut(&T) -> usize,
) -> (Vec<T>, usize) {
    let mut seen = FastSet::default();
    let mut unique = Vec::new();
    let mut total_bytes = 0usize;
    for buffer in buffers {
        if seen.insert(key_of(&buffer)) {
            total_bytes = total_bytes.saturating_add(bytes_of(&buffer));
            unique.push(buffer);
        }
    }
    (unique, total_bytes)
}

/// Deduplicates upload `ID3D12Resource` handles by raw COM pointer and retires
/// them in one `retire_release` batch weighted by unique buffer bytes.
fn retire_unique_upload_buffers(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let (unique, bytes) = dedup_buffers_by_key(
        buffers,
        |b| b.as_raw() as usize,
        |b| {
            // SAFETY: live D3D12 buffer resource.
            usize::try_from(unsafe { b.GetDesc() }.Width).unwrap_or(usize::MAX)
        },
    );
    if !unique.is_empty() {
        retire_release(bytes, unique);
    }
}

/// Whether overlapping copy runs on the `COPY` queue may be batched into a
/// single command list with `D3D12_BARRIER_TYPE_GLOBAL` enhanced barriers.
///
/// Explicit `LARP_COPY_ENHANCED_BARRIER=1|0` overrides. Defaults to `false` on
/// AMD GPUs (avoiding `0x887A0006` SDMA `COPY`-queue hangs on Windows AMD
/// drivers; `larpcity/larp#2593`), and `true` on NVIDIA/Intel.
fn copy_enhanced_barrier_enabled_for(asked: Option<bool>, is_amd: bool) -> bool {
    asked.unwrap_or(!is_amd)
}

fn copy_enhanced_barrier_enabled(is_amd: bool) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var_os("LARP_COPY_ENHANCED_BARRIER").and_then(|v| {
            let s = v.to_string_lossy();
            match s.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" | "yes" => Some(true),
                "0" | "off" | "false" | "no" => Some(false),
                _ => None,
            }
        })
    });
    copy_enhanced_barrier_enabled_for(asked, is_amd)
}

#[cfg(test)]
mod copy_enhanced_barrier_and_rt_meet_tests {
    use super::super::{Touch, copy_enhanced_barrier_enabled_for, meet};

    #[test]
    fn copy_enhanced_barrier_defaults_off_on_amd_and_honors_override() {
        assert!(!copy_enhanced_barrier_enabled_for(None, true));
        assert!(copy_enhanced_barrier_enabled_for(None, false));
        assert!(copy_enhanced_barrier_enabled_for(Some(true), true));
        assert!(!copy_enhanced_barrier_enabled_for(Some(false), false));
    }

    #[test]
    fn meet_orders_cross_queue_rt_writes_without_serializing_non_rt() {
        let rt_write = Touch { rt_write: true, ..Touch::default() };
        let rt_read = Touch { rt_read: true, ..Touch::default() };
        let plain = Touch::default();
        assert!(meet(&rt_write, &rt_read).order);
        assert!(meet(&rt_read, &rt_write).order);
        assert!(meet(&rt_write, &rt_write).order);
        assert!(!meet(&rt_read, &rt_read).order);
        assert!(!meet(&rt_write, &plain).order);
    }
}

#[cfg(test)]
mod mips_retire_batch_tests {
    use super::super::dedup_buffers_by_key;

    #[test]
    fn deduplicates_upload_buffers_and_counts_unique_bytes_once() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Buf {
            ptr: usize,
            bytes: usize,
        }

        let arena_a = Buf { ptr: 0x1000, bytes: 32 << 20 };
        let own_b = Buf { ptr: 0x2000, bytes: 12 << 20 };
        let arena_c = Buf { ptr: 0x3000, bytes: 32 << 20 };

        let input = [arena_a, arena_a, own_b, arena_a, arena_c, own_b];
        let (unique, total_bytes) = dedup_buffers_by_key(input, |b| b.ptr, |b| b.bytes);

        assert_eq!(unique, vec![arena_a, own_b, arena_c]);
        assert_eq!(total_bytes, (32 + 12 + 32) << 20);

        let (empty, empty_bytes) = dedup_buffers_by_key(Vec::<Buf>::new(), |b| b.ptr, |b| b.bytes);
        assert!(empty.is_empty());
        assert_eq!(empty_bytes, 0);
    }
}

#[cfg(test)]
mod in_flight_tests {
    use super::super::*;

    /// A compute list as the host records one: a marker, the command, a
    /// barrier of the newer kind.
    #[test]
    fn the_newer_barrier_bounds_the_commands_in_flight() {
        const MARKER: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_SETMARKER;
        const BARRIER: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_BARRIER;
        let history = [
            MARKER,
            D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
            BARRIER,
            MARKER,
            D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT,
            BARRIER,
            MARKER,
            D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
            BARRIER,
        ];
        let markers = [(0, "first".to_owned()), (3, "second".to_owned()), (6, "third".to_owned())];
        // Stopped at the barrier behind the indirect execution.
        let text = in_flight(&history, &markers, 5);
        assert!(text.starts_with(", commands 3..6 between its barriers:"), "{text}");
        assert!(text.contains("command 4 (op 5): second"), "{text}");
        assert!(!text.contains("first") && !text.contains("third"), "{text}");
    }
}

mod fullscreen_tests {
    use super::super::*;

    #[test]
    fn borderless_style_drops_frame_sets_popup_only_on_wine_and_is_idempotent() {
        let initial = (WS_OVERLAPPEDWINDOW | WS_VISIBLE).0 as isize;
        let wine = borderless_style(initial, true);
        assert_eq!(wine & (WS_OVERLAPPEDWINDOW.0 as isize), 0);
        assert_ne!(wine & (WS_POPUP.0 as isize), 0);
        assert_ne!(wine & (WS_VISIBLE.0 as isize), 0);
        assert_eq!(borderless_style(wine, true), wine);

        let native = borderless_style(initial, false);
        assert_eq!(native & (WS_OVERLAPPEDWINDOW.0 as isize), 0);
        assert_eq!(native & (WS_POPUP.0 as isize), 0);
        assert_ne!(native & (WS_VISIBLE.0 as isize), 0);
        assert_eq!(borderless_style(native, false), native);
    }

    #[test]
    fn restored_style_preserves_live_visibility() {
        let saved_hidden = WS_OVERLAPPEDWINDOW.0 as isize;
        let current_visible = (WS_POPUP | WS_VISIBLE).0 as isize;
        let restored = restored_style(saved_hidden, current_visible);
        assert_ne!(restored & (WS_VISIBLE.0 as isize), 0);
        assert_eq!(restored & (WS_OVERLAPPEDWINDOW.0 as isize), saved_hidden);
    }
}
