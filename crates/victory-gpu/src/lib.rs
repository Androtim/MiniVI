//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ahead;
mod ambient;
#[cfg(windows)]
mod mirror;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
#[cfg(windows)]
mod detile;
pub mod device;
#[cfg(windows)]
mod drivercache;
#[cfg(windows)]
mod draw;
mod ds_hold;
pub mod dxgi;
#[cfg(windows)]
pub mod ending;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
mod host;
#[cfg(windows)]
pub mod hwrt;
/// Build version embedded at compile time (release tag e.g. `v2026.12.03.04`,
/// or short git commit SHA on development builds).
pub const BUILD_VERSION: &str = env!("VICTORY_BUILD_VERSION");

/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod land;
pub mod list;
mod listcpu;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(windows)]
mod quiet;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
#[cfg(windows)]
mod trim;
#[cfg(windows)]
mod fetchmem;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod rootcache;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
pub mod streamline;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
pub mod window;
#[cfg(windows)]
mod texback;

pub use ds_hold::{PendingWrite as PendingTitleWrite, enabled as ds_hold_enabled, register as title_memory_write_pending};
#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use host::telemetry::{gameplay_elapsed_ms, in_gameplay};
#[cfg(not(windows))]
pub fn in_gameplay() -> bool {
    false
}
#[cfg(not(windows))]
pub fn gameplay_elapsed_ms() -> Option<u64> {
    None
}
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// What the host has left to commit (physical memory and page file), in
/// bytes, if reported by Windows.
#[cfg(windows)]
pub fn commit_left() -> Option<u64> {
    host::commit_left()
}

#[cfg(not(windows))]
pub fn commit_left() -> Option<u64> {
    None
}

/// Whether the host has `<= 18 GiB` total physical RAM (e.g. 16 GB PCs).
#[cfg(windows)]
pub fn tiny_host_ram() -> bool {
    residency::tiny_host_ram()
}

#[cfg(not(windows))]
pub fn tiny_host_ram() -> bool {
    false
}

/// Registers an external cache trim callback invoked by the periodic host
/// memory sweep whenever host commit/RAM is pressured (`critical == true`
/// requests an aggressive drain).
#[cfg(windows)]
pub fn register_pressure_trim(cb: fn(bool)) {
    host::register_pressure_trim(cb);
}

#[cfg(not(windows))]
pub fn register_pressure_trim(_cb: fn(bool)) {}
#[cfg(windows)]
pub use inplace::{
    SectionWindow, title_memory_freeing, title_memory_section, title_memory_section_gone,
    title_memory_section_window, title_memory_view,
};
#[cfg(windows)]
pub use shadow::title_memory_write_combined;
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, title_memory_allocated, title_memory_decommitted, title_memory_freed,
    title_memory_freed_gathered, title_memory_made_real, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_splitting, title_memory_unmapping, title_memory_written, use_lazy_views,
    use_soft_views, writing as kernel_will_write,
};
