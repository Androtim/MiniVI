#[cfg(all(windows, not(feature = "diagnostics")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> anyhow::Result<()> {
    larp::run_cli()
}
