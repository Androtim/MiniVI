//! `XAudio2_9.dll`: the host's own XAudio2, with what the title asks of it
//! logged. The console's API is the PC's 2.9 one (`XAudio2Create` is
//! ordinal 1 on both), so calls pass through; only the engine's creation
//! and its voices' are watched. The title's video player (Bink) plays its
//! sound through XAudio2 alone (the title's own sound has its own path):
//! with a call refused by the host, a video played without sound and
//! nothing said so (a TV in the game, 2026-11-28).
//!
//! A mastering voice the host refuses is asked for again as the PC's
//! default one (the console's arguments can name its own devices and
//! stream categories).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::xgameruntime::HRESULT;
use crate::{HleExport, HleModule, hle_export};

type Create = unsafe extern "system" fn(*mut *mut c_void, u32, u32) -> HRESULT;
type CreateSource = unsafe extern "system" fn(
    *mut c_void,
    *mut *mut c_void,
    *const u8,
    u32,
    f32,
    *mut c_void,
    *const c_void,
    *const c_void,
) -> HRESULT;
type CreateMastering =
    unsafe extern "system" fn(*mut c_void, *mut *mut c_void, u32, u32, u32, *const u16, *const c_void, u32) -> HRESULT;

/// IXAudio2's methods: IUnknown 3, then RegisterForCallbacks,
/// UnregisterForCallbacks, CreateSourceVoice (5), CreateSubmixVoice,
/// CreateMasteringVoice (7), StartEngine, StopEngine, CommitChanges,
/// GetPerformanceData, SetDebugConfiguration.
const METHODS: usize = 13;
const CREATE_SOURCE: usize = 5;
const CREATE_MASTERING: usize = 7;
/// `AudioCategory_GameEffects`.
const GAME_EFFECTS: u32 = 6;

/// The host's methods, and ours: theirs with the two creations watched.
struct Tables {
    host: [usize; METHODS],
    ours: &'static [usize; METHODS],
}

static TABLES: OnceLock<Tables> = OnceLock::new();
/// Engines, source voices and mastering voices made; and refused.
static MADE: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
static REFUSED: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];

/// Whether to say more of the `n`th call of a kind: the first few, then
/// every power of two.
fn tell(n: u32) -> bool {
    n <= 4 || n.is_power_of_two()
}

#[allow(non_snake_case)]
unsafe extern "system" fn XAudio2Create(out: *mut *mut c_void, flags: u32, processor: u32) -> HRESULT {
    static HOST: OnceLock<Option<usize>> = OnceLock::new();
    let Some(host) = *HOST.get_or_init(|| crate::host::function("xaudio2_9.dll", "XAudio2Create")) else {
        tracing::warn!("XAudio2Create: no host XAudio2; the title's videos play without sound");
        return 0x8000_4005_u32 as i32;
    };
    // SAFETY: the host's XAudio2Create, with what the title passed.
    let hr = unsafe { std::mem::transmute::<usize, Create>(host)(out, flags, processor) };
    if hr < 0 {
        let n = REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        if tell(n) {
            tracing::warn!(
                flags = format_args!("{flags:#x}"),
                processor = format_args!("{processor:#x}"),
                hr = format_args!("{hr:#x}"),
                n,
                "XAudio2Create refused by the host; that sound is not played"
            );
        }
        return hr;
    }
    let n = MADE[0].fetch_add(1, Ordering::Relaxed) + 1;
    if tell(n) {
        tracing::info!(flags = format_args!("{flags:#x}"), processor = format_args!("{processor:#x}"), n, "XAudio2Create");
    }
    // SAFETY: `out` holds the new engine (the call succeeded).
    unsafe { watch(*out) };
    hr
}

/// Points `engine` at our copy of its methods.
///
/// # Safety
/// `engine` is null or a live IXAudio2 of the host's.
unsafe fn watch(engine: *mut c_void) {
    if engine.is_null() {
        return;
    }
    let table = engine.cast::<*const [usize; METHODS]>();
    // SAFETY: an engine's first word is its method table.
    let host = unsafe { **table };
    let tables = TABLES.get_or_init(|| {
        let mut ours = host;
        ours[CREATE_SOURCE] = create_source as *const () as usize;
        ours[CREATE_MASTERING] = create_mastering as *const () as usize;
        Tables {
            host,
            ours: Box::leak(Box::new(ours)),
        }
    });
    // An engine of another class (not seen) is left as it is.
    if tables.host == host {
        // SAFETY: as above; our table outlives every engine.
        unsafe { *table = tables.ours };
    }
}

fn host_method(i: usize) -> usize {
    TABLES.get().map_or(0, |t| t.host[i])
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn create_source(
    this: *mut c_void,
    out: *mut *mut c_void,
    format: *const u8,
    flags: u32,
    ratio: f32,
    callback: *mut c_void,
    sends: *const c_void,
    effects: *const c_void,
) -> HRESULT {
    // SAFETY: the host's method (set before any engine is watched), with
    // what the title passed.
    let hr = unsafe {
        std::mem::transmute::<usize, CreateSource>(host_method(CREATE_SOURCE))(
            this, out, format, flags, ratio, callback, sends, effects,
        )
    };
    let refused = hr < 0;
    let n = if refused { &REFUSED[1] } else { &MADE[1] }.fetch_add(1, Ordering::Relaxed) + 1;
    if tell(n) {
        // WAVEFORMATEX: tag, channels, rate, bytes a second, block, bits.
        let mut f = [0u8; 16];
        if !format.is_null() {
            // SAFETY: the title passes a whole WAVEFORMATEX (16 bytes and more).
            unsafe { std::ptr::copy_nonoverlapping(format, f.as_mut_ptr(), 16) };
        }
        let tag = u16::from_le_bytes([f[0], f[1]]);
        let channels = u16::from_le_bytes([f[2], f[3]]);
        let rate = u32::from_le_bytes([f[4], f[5], f[6], f[7]]);
        let bits = u16::from_le_bytes([f[14], f[15]]);
        if refused {
            tracing::warn!(
                tag = format_args!("{tag:#x}"),
                channels,
                rate,
                bits,
                flags = format_args!("{flags:#x}"),
                hr = format_args!("{hr:#x}"),
                n,
                "an XAudio2 source voice refused by the host; that sound is not played"
            );
        } else {
            tracing::info!(tag = format_args!("{tag:#x}"), channels, rate, bits, flags = format_args!("{flags:#x}"), n, "an XAudio2 source voice");
        }
    }
    hr
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn create_mastering(
    this: *mut c_void,
    out: *mut *mut c_void,
    channels: u32,
    rate: u32,
    flags: u32,
    device: *const u16,
    effects: *const c_void,
    category: u32,
) -> HRESULT {
    let host = host_method(CREATE_MASTERING);
    // SAFETY: the host's method, with what the title passed.
    let mut hr = unsafe {
        std::mem::transmute::<usize, CreateMastering>(host)(this, out, channels, rate, flags, device, effects, category)
    };
    let asked = (channels, rate, flags, !device.is_null(), category);
    let again = hr < 0;
    if again {
        // The PC's default device, as it likes it.
        // SAFETY: as above, with the defaults.
        hr = unsafe {
            std::mem::transmute::<usize, CreateMastering>(host)(this, out, 0, 0, 0, std::ptr::null(), effects, GAME_EFFECTS)
        };
    }
    let n = if hr < 0 { &REFUSED[2] } else { &MADE[2] }.fetch_add(1, Ordering::Relaxed) + 1;
    if again {
        tracing::warn!(
            ?asked,
            hr = format_args!("{hr:#x}"),
            n,
            "an XAudio2 mastering voice refused as asked; asked again as the default one"
        );
    } else if tell(n) {
        tracing::info!(?asked, n, "an XAudio2 mastering voice");
    }
    hr
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xaudio2",
        dlls: &["xaudio2_9.dll"],
        exports: vec![
            hle_export!(XAudio2Create),
            HleExport {
                name: "#1",
                address: XAudio2Create as *const () as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host's engine is made through the shim and its voices through
    /// our methods: a mastering voice and a 16-bit stereo source voice.
    #[test]
    fn an_engine_and_its_voices_pass_through() {
        let mut engine: *mut c_void = std::ptr::null_mut();
        // SAFETY: as a title calls it.
        if unsafe { XAudio2Create(&mut engine, 0, 1) } < 0 {
            return; // no audio service on this machine
        }
        // SAFETY: a live engine; its table is ours now.
        let table = unsafe { **engine.cast::<*const [usize; METHODS]>() };
        assert_eq!(table[CREATE_MASTERING], create_mastering as *const () as usize);
        assert_eq!(table[CREATE_SOURCE], create_source as *const () as usize);
        let mut master: *mut c_void = std::ptr::null_mut();
        // SAFETY: the engine's method through its table.
        let hr = unsafe {
            std::mem::transmute::<usize, CreateMastering>(table[CREATE_MASTERING])(
                engine,
                &mut master,
                0,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                GAME_EFFECTS,
            )
        };
        let release = |engine: *mut c_void| {
            // SAFETY: IUnknown::Release of a live engine.
            unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void) -> u32>(table[2])(engine) };
        };
        if hr < 0 {
            release(engine);
            return; // no audio device
        }
        let mut format = [0u8; 18];
        format[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
        format[2..4].copy_from_slice(&2u16.to_le_bytes());
        format[4..8].copy_from_slice(&48000u32.to_le_bytes());
        format[8..12].copy_from_slice(&(48000u32 * 4).to_le_bytes());
        format[12..14].copy_from_slice(&4u16.to_le_bytes());
        format[14..16].copy_from_slice(&16u16.to_le_bytes());
        let before = MADE[1].load(Ordering::Relaxed);
        let mut voice: *mut c_void = std::ptr::null_mut();
        // SAFETY: as above.
        let hr = unsafe {
            std::mem::transmute::<usize, CreateSource>(table[CREATE_SOURCE])(
                engine,
                &mut voice,
                format.as_ptr(),
                0,
                2.0,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        assert!(hr >= 0, "{hr:#x}");
        assert!(MADE[1].load(Ordering::Relaxed) > before);
        // IXAudio2Voice::DestroyVoice is a voice's method 18 (no IUnknown).
        let destroy = |v: *mut c_void| {
            // SAFETY: a live voice's own method.
            unsafe {
                let t = **v.cast::<*const [usize; 19]>();
                std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void)>(t[18])(v);
            }
        };
        destroy(voice);
        destroy(master);
        release(engine);
    }
}
