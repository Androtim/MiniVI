#[cfg(all(windows, not(feature = "diagnostics")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(all(windows, feature = "diagnostics"))]
#[global_allocator]
static GLOBAL: larp_gpu::Counting<mimalloc::MiMalloc> = larp_gpu::Counting(mimalloc::MiMalloc);

// ABI-verified mimalloc v3 `mi_option_e` IDs (`libmimalloc-sys 0.1.49`).
#[cfg(windows)]
const MI_OPTION_PURGE_DELAY: i32 = 15;
#[cfg(windows)]
const MI_OPTION_PAGE_COMMIT_ON_DEMAND: i32 = 40;

#[cfg(windows)]
unsafe extern "C" {
    fn mi_option_set_default(option: i32, value: std::ffi::c_long);
}

fn main() -> anyhow::Result<()> {
    #[cfg(windows)]
    // SAFETY: updates mimalloc's default option table before worker threads
    // allocate; explicit `MIMALLOC_*` environment variables still override.
    unsafe {
        mi_option_set_default(MI_OPTION_PURGE_DELAY, 200);
        mi_option_set_default(MI_OPTION_PAGE_COMMIT_ON_DEMAND, 1);
    }
    larp::run_cli()
}
