//! AMD's shader compiler (`amdxc64.dll`, RDNA 4 / RX 9070) reads a null pointer
//! during `CreateComputePipelineState` when a buffer's size query (`getDimensions`)
//! shares the same uniform heap handle as the buffer's loads. Giving the size query
//! its own heap handle marked non-uniform prevents the compiler from merging them.
//!
//! Adapted from GPL-3.0 `KyleS98/VIctory-Neo` commit `b368b6d` (originally ported
//! from `trustno1-coder/VIctory-NVIDIA` `66da8aaa`, `DexNom/VIctory#62`, and
//! `fxceless/victory-fork#1213`).

use super::super::bitcode::V;
use super::{Lower, Site, Source, Why};

impl Lower<'_> {
    /// Returns the heap handle used to query a descriptor's dimensions/size
    /// (`descriptor_data`): for a buffer whose descriptor every lane shares,
    /// creates a dedicated heap handle marked non-uniform without incrementing
    /// `nonuniform_handles` (its index is uniform across lanes); otherwise falls
    /// back to the view's regular handle. Includes `raw_twin` adjustment so the
    /// queried size matches the view the loads actually read.
    pub(super) fn size_view_handle(
        &mut self,
        site: Site,
        first: u8,
        src: &Source,
        props: (u32, u32),
        buffer: bool,
    ) -> Result<V, Why> {
        if !buffer || self.x.res.waterfall.loads.contains(&site) {
            return self.handle(site, src, false, props);
        }
        let index = self.heap_index(site, first, false)?;
        let (index, bounded) = self.raw_twin(src, index, false, props);
        let h = self.s.heap_handle_at(self.cur, index, false, true, props, bounded);
        self.s.nonuniform_handles -= 1;
        Ok(h)
    }
}
