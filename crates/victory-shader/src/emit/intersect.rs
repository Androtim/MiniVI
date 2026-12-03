//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (a second one only for a 128-byte box node
//! that ends a 64 KiB page, [`Lower::bvh_second_words`]).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
    /// Opt-in for unit tests to lower with `VICTORY_BVH_NO_HIT=1`.
    pub(in crate::emit) static TEST_NO_HIT: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Opt-in for unit tests to lower with `VICTORY_BVH_MISS=1`.
    pub(in crate::emit) static TEST_MISS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

thread_local! {
    /// Whether the program currently being translated traces shadow rays
    /// ([`occlusion_program`]).
    pub(in crate::emit) static OCCLUSION: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Sets thread-local `OCCLUSION` for `container` while running `f`, restoring
/// its prior value on return or unwind.
pub(in crate::emit) fn with_program<T>(container: &[u8], f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            OCCLUSION.set(self.0);
        }
    }
    let _reset = Reset(OCCLUSION.replace(occlusion_program(container)));
    f()
}

/// Returns whether `container` is a shadow-ray shader (`CS_RaytraceShadows*`).
/// Such shaders only mark a pixel occluded when traversal ends on a triangle hit;
/// unless `VICTORY_SHADOW_RAYS_LIT=1` is set, unbuilt-structure misses would leave
/// shadow rays unshadowed and produce bright dots across shaded surfaces.
pub(in crate::emit) fn occlusion_program(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RaytraceShadows";
    !shadow_rays_lit() && container.windows(NAME.len()).any(|w| w == NAME)
}

/// `VICTORY_SHADOW_RAYS_LIT=1`: shadow rays miss nodes like other rays when
/// ray-tracing structures are not built (keyed in the shader cache).
fn shadow_rays_lit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADOW_RAYS_LIT").is_some_and(|v| v == "1"))
}

/// Child pointer returned by a box node for shadow rays without structures: a
/// kind-0 triangle one node past the structure base, so traversal follows it
/// without reading memory and does not treat it as zero ("no hit").
const OCCLUDER: u32 = 8;

/// Hit distance fraction along the ray returned for synthetic shadow occlusion.
const OCCLUDER_AT: f32 = 0.996;

fn bvh_override_enabled(requested: bool, builder: bool, hw_rt: bool) -> bool {
    let builder_active = !hw_rt && builder;
    requested && !builder_active
}

fn bvh_override_active(override_var: &str) -> bool {
    let builder = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
    bvh_override_enabled(
        std::env::var_os(override_var).is_some_and(|v| v == "1"),
        builder,
        crate::emit::hw_rt(),
    )
}

/// `VICTORY_BVH_NO_HIT=1` (disabled when `VICTORY_BVH_BUILDER=1` without `VICTORY_HW_RT=1`): node tests
/// short-circuit without reading `SLOT_MEMORY` or touching `SLOT_FAULTS`
/// (returning miss, or synthetic occlusion for `CS_RaytraceShadows*` unless
/// `VICTORY_SHADOW_RAYS_LIT=1`).
fn no_hit() -> bool {
    #[cfg(test)]
    if TEST_NO_HIT.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bvh_override_active("VICTORY_BVH_NO_HIT"))
}

/// `VICTORY_BVH_MISS=1` (disabled when `VICTORY_BVH_BUILDER=1` without `VICTORY_HW_RT=1`): node tests
/// miss (or return synthetic occlusion for `CS_RaytraceShadows*`) with no
/// title-memory reads (keyed in the shader cache).
pub(in crate::emit) fn bvh_miss() -> bool {
    #[cfg(test)]
    if TEST_MISS.get() {
        return true;
    }
    // With `VICTORY_HW_RT=1`, the console traversal structures are replaced by
    // host DXR 1.1 structures; any unlifted loop must fall back to miss/occlusion
    // rather than walking unpopulated console BVH memory.
    if crate::emit::hw_rt() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bvh_override_active("VICTORY_BVH_MISS"))
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the copy's raw view, the byte in it, the node's title
    /// address, and whether its page had a copy.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + u16::from(k)));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let c = self.cur;
        if no_hit() || bvh_miss() {
            // Structures are not built: skip memory/fault-buffer lookups entirely.
            let (k4, k6) = (self.s.m.i32(4), self.s.m.i32(6));
            let pair = self.s.m.bin(c, Bin::And, pointer, k6);
            let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
            let none = self.s.m.i32(bvh::NONE);
            if OCCLUSION.get() {
                // Shadow rays return synthetic occlusion so shaded pixels stay shadowed.
                let k7 = self.s.m.i32(7);
                let kind = self.s.m.bin(c, Bin::And, pointer, k7);
                let is_triangle = self.s.m.cmp(c, pred::IULT, kind, k4);
                let at = self.s.m.f32(OCCLUDER_AT.to_bits());
                let t = self.s.m.bin(c, Bin::Mul, ray.extent, at);
                let far = self.s.m.f32(1e38f32.to_bits());
                let near = self.s.m.cmp(c, pred::OLT, t, far);
                let t = self.s.m.select(c, near, t, far);
                let t = self.as_int(t);
                let hit = [1.0f32, 0.25, 0.25].map(|f| self.s.m.i32(f.to_bits()));
                let child = self.s.m.i32(OCCLUDER);
                let boxes = [child, none, none, none];
                let triangle = [t, hit[0], hit[1], hit[2]];
                for k in 0..4 {
                    let miss = self.s.m.i32(bvh::MISS[k].to_bits());
                    let leaf = self.s.m.select(c, is_triangle, triangle[k], miss);
                    let r = self.s.m.select(c, is_box, boxes[k], leaf);
                    self.write(inst, Reg::V(dst + k as u16), r, guard);
                }
                return Ok(());
            }
            for (k, miss) in bvh::MISS.into_iter().enumerate() {
                let miss = self.s.m.i32(miss.to_bits());
                let r = self.s.m.select(c, is_box, none, miss);
                self.write(inst, Reg::V(dst + k as u16), r, guard);
            }
            return Ok(());
        }
        let resource_node = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                Some(NodeAt::Buffer { handle, byte })
            }
            BvhNodes::Memory { .. } => None,
        };
        let memory_words = match nodes {
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                Some(words)
            }
            BvhNodes::Resource => None,
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let valid = self.s.m.cmp(head, pred::IULT, kind, k6);
        let (valid_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(valid, valid_block, join));
        self.cur = valid_block;
        // Directory lookup runs inside both the lane guard and `kind < 6`, so
        // finished/inactive lanes and kind 6/7 misses never touch `SLOT_MEMORY`
        // or widen the non-uniform descriptor waterfall.
        let at = match (resource_node, memory_words) {
            (Some(node), None) => node,
            (None, Some(words)) => {
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the box/triangle branch:
                // a node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                let (handle, byte, mapped) = self.bvh_memory(low, high, None, false);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
            _ => unreachable!(),
        };
        // Both box nodes (kinds 4, 5) and triangle nodes (kinds 0..=3) consume
        // bytes 0..63 (one 64-byte cache line): load all 16 dwords once before
        // diverging on `is_box` so mixed box+triangle waves coalesce their node
        // fetch and triangle leaves avoid a dependent `id -> vertex` load stall
        // and extra descriptor waterfalls.
        let first_all = self.bvh_node_words(at, None, 0, 16);
        let branch_block = self.cur;
        let is_box = self.s.m.cmp(branch_block, pred::IUGE, kind, k4);
        let (box_block, triangle_block) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(branch_block, Term::CondBr(is_box, box_block, triangle_block));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, &first_all, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(&first_all, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): the hardware
        // returns 0xFFFFFFFF in all four dwords (AMD GPURT
        // IntersectCommon.hlsl: "User defined node. HW returns -1"); a
        // traversal tells such a node by that answer and handles it itself
        // (an instance: the ray goes into the object's structure).
        let other = [u32::MAX; 4].map(|v| self.s.m.i32(v));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], head),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u16), r, guard);
        }
        Ok(())
    }

    /// Title memory at `low`/`high` for a node's bytes: the raw view of the
    /// host copy holding the address and the byte in that view
    /// ([`Lower::memory`]: a page the host has no copy of reads zeros and
    /// is left for the host to fetch, for lanes that run).
    /// `top`: the code is in no branch of the instruction's own, so the loads
    /// that come after it may take the node's page from this look
    /// ([`Lower::memory_near`]).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>, top: bool) -> (V, V, V) {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return (handle, at, inside);
        }
        let (handle, byte) = if top {
            self.memory_near(low, high, (low, high), guard)
        } else {
            self.memory(low, high, guard, false)
        };
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped)
    }

    /// The 12 dwords of the second 64 bytes of a 128-byte node, and for a
    /// node in title memory whether those bytes have a copy. Goes on in
    /// another block.
    ///
    /// In title memory the second half lies in the first half's 64 KiB page
    /// unless the node begins in the page's last 64 bytes: the same directory
    /// entry, so the same copy, 64 bytes on, and a page that is not there was
    /// noted by the first half's look. Only a node that ends a page is looked
    /// up again (one node in 1,024, in a branch of its own): every other box
    /// node of 128 bytes cost a second look in the directory, a second fault
    /// test and a second view picked by index, with every step of every ray.
    fn bvh_second_words(&mut self, at: NodeAt) -> (Vec<V>, Option<V>) {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                (self.bvh_node_words(NodeAt::Buffer { handle, byte }, None, 0, 12), None)
            }
            NodeAt::Memory { low, high, .. } if !crate::emit::memory_near() => {
                // (As it was: `VICTORY_MEMORY_NEAR=0`.)
                let (low, high) = self.address_plus(low, high, 64);
                let (handle, byte, mapped) = self.bvh_memory(low, high, None, false);
                let second = NodeAt::Memory { handle, byte, low, high, mapped };
                (self.bvh_node_words(second, None, 0, 12), Some(mapped))
            }
            NodeAt::Memory { handle, byte, low, high, mapped } => {
                let head = self.cur;
                let (in_page, last_whole, size) = (self.s.m.i32(0xFFFF), self.s.m.i32(0xFF80), self.s.m.i32(64));
                let within = self.s.m.bin(head, Bin::And, low, in_page);
                // The second half ends at `within` + 127: inside the page up
                // to 0xFF80, whether the address is on 64 bytes (a node's
                // always is, [`Lower::bvh_address`]) or not.
                let leaves = self.s.m.cmp(head, pred::IUGT, within, last_whole);
                let (far, near, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::CondBr(leaves, far, near));
                // The same page: the same copy, 64 bytes on.
                self.cur = near;
                let near_byte = self.s.m.bin(near, Bin::Add, byte, size);
                let near_at = NodeAt::Memory { handle, byte: near_byte, low, high, mapped };
                let near_words = self.bvh_node_words(near_at, None, 0, 12);
                let near_end = self.cur;
                self.s.m.terminate(near_end, Term::Br(join));
                // The next page: a place, and a copy, of its own maybe.
                self.cur = far;
                let (far_low, far_high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                let (far_handle, far_byte, far_mapped) = self.bvh_memory(far_low, far_high, None, false);
                let far_at = NodeAt::Memory {
                    handle: far_handle,
                    byte: far_byte,
                    low: far_low,
                    high: far_high,
                    mapped: far_mapped,
                };
                let far_words = self.bvh_node_words(far_at, None, 0, 12);
                let far_end = self.cur;
                self.s.m.terminate(far_end, Term::Br(join));
                self.cur = join;
                let i32t = self.s.t.i32;
                let words = near_words
                    .iter()
                    .zip(&far_words)
                    .map(|(&n, &f)| {
                        let phi = self.s.m.phi(join, i32t);
                        self.s.m.set_phi(phi, vec![(n, near_end), (f, far_end)]);
                        phi
                    })
                    .collect();
                let i1t = self.s.m.type_of(mapped);
                let there = self.s.m.phi(join, i1t);
                self.s.m.set_phi(there, vec![(mapped, near_end), (far_mapped, far_end)]);
                (words, Some(there))
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let align_bytes = if base.is_none() && offset.is_multiple_of(16) { 16 } else { 4 };
        let (handle, byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        self.raw_load_words(handle, byte, base, offset, count, align_bytes)
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// Tests a single AABB (`[min_x, min_y, min_z, max_x, max_y, max_z]`)
    /// against `ray` in `self.cur`, returning `(hit_child_or_none, enter_or_inf)`.
    #[allow(clippy::too_many_arguments)]
    fn bvh_test_box(
        &mut self,
        bx: [V; 6],
        child: V,
        mapped: Option<V>,
        ray: &Ray,
        inverse: [V; 3],
        none: V,
        infinity: V,
        fzero: V,
        sort: bool,
    ) -> (V, V) {
        let c = self.cur;
        let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
        for a in 0..3 {
            // Keep `(b - origin) * inverse` exact: when `dir[a] == 0`,
            // `inverse[a]` is `±f32::MAX` and `origin * inverse` overflows
            // to `±inf` for `|origin| > 1`, making `fma(b, inv, -inf)` NaN.
            let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
            let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
            let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
            let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
            near[a] = self.binary(36, low, high);
            far[a] = self.binary(35, low, high);
        }
        let enter = self.binary(35, near[0], near[1]);
        let enter = self.binary(35, enter, near[2]);
        let leave = self.binary(36, far[0], far[1]);
        let leave = self.binary(36, leave, far[2]);
        let from = self.binary(35, enter, fzero);
        // Ordered compares: a NaN anywhere is a miss.
        let through = self.s.m.cmp(c, pred::OGE, leave, from);
        let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
        let off = self.is_nan_f32(bx[0]);
        let on = self.s.m.bool(true);
        let on = self.s.m.bin(c, Bin::Xor, off, on);
        let hit = self.s.m.bin(c, Bin::And, through, before);
        let hit = self.s.m.bin(c, Bin::And, hit, on);
        let has_child = self.s.m.cmp(c, pred::NE, child, none);
        let hit = self.s.m.bin(c, Bin::And, hit, has_child);
        let hit = match mapped {
            Some(there) => self.s.m.bin(c, Bin::And, hit, there),
            None => hit,
        };
        let id = self.s.m.select(c, hit, child, none);
        let dist = if sort {
            self.s.m.select(c, hit, enter, infinity)
        } else {
            infinity
        };
        (id, dist)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    ///
    /// Tests boxes one at a time inside each branch (consuming boxes 0-1
    /// before loading the second 64 bytes of a 32-bit node, and unpacking
    /// only 6 `f16` coordinates at a time for a 16-bit node) so only the 4
    /// child IDs (+ 4 distances when sorting) cross the join block instead of
    /// 24 float PHIs.
    fn bvh_boxes(&mut self, at: NodeAt, first_all: &[V], kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = &first_all[0..4];
        let first_words = &first_all[4..16];
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let first_mapped = match at {
            NodeAt::Memory { mapped, .. } => Some(mapped),
            NodeAt::Buffer { .. } => None,
        };
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));

        // 32-bit floats: test boxes 0 and 1 from `first_words` BEFORE fetching
        // the second 64 bytes so those 12 VGPRs are free across `bvh_second_words`.
        self.cur = wide_block;
        let mut wide_ids = [none; 4];
        let mut wide_dists = [infinity; 4];
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(first_words[6 * n + k]));
            (wide_ids[n], wide_dists[n]) = self.bvh_test_box(
                bx,
                children[n],
                first_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let (rest, second_mapped) = self.bvh_second_words(at);
        let both_mapped = match (first_mapped, second_mapped) {
            (Some(first), Some(last)) => Some(self.s.m.bin(self.cur, Bin::And, first, last)),
            _ => None,
        };
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(rest[6 * n + k]));
            (wide_ids[2 + n], wide_dists[2 + n]) = self.bvh_test_box(
                bx,
                children[2 + n],
                both_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let wide_end = self.cur;
        self.s.m.terminate(wide_end, Term::Br(join));

        // 16-bit floats: unpack only one box (6 halves from 3 dwords) at a time
        // and run its slab test immediately so peak live floats stay at 6.
        self.cur = half_block;
        let f32t = self.s.t.f32;
        let k16 = self.s.m.i32(16);
        let mut half_ids = [none; 4];
        let mut half_dists = [infinity; 4];
        for n in 0..4 {
            let bx = std::array::from_fn(|k| {
                let mut h = first_words[3 * n + k / 2];
                if k % 2 == 1 {
                    h = self.s.m.bin(half_block, Bin::LShr, h, k16);
                }
                // The conversion reads the low 16 bits.
                self.s.op(
                    half_block,
                    "legacyF16ToF32",
                    Attr::ReadNone,
                    f32t,
                    131,
                    &[h],
                )
            });
            (half_ids[n], half_dists[n]) = self.bvh_test_box(
                bx,
                children[n],
                first_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let half_end = self.cur;
        self.s.m.terminate(half_end, Term::Br(join));

        self.cur = join;
        let c = join;
        let i32t = self.s.t.i32;
        let mut ids = [none; 4];
        for n in 0..4 {
            let phi = self.s.m.phi(c, i32t);
            self.s
                .m
                .set_phi(phi, vec![(wide_ids[n], wide_end), (half_ids[n], half_end)]);
            ids[n] = phi;
        }
        if sort {
            let mut distances = [infinity; 4];
            for n in 0..4 {
                let phi = self.s.m.phi(c, f32t);
                self.s
                    .m
                    .set_phi(phi, vec![(wide_dists[n], wide_end), (half_dists[n], half_end)]);
                distances[n] = phi;
            }
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// Extracts the 9 vertex dwords (`3 x 3` floats) of triangle `kind` (`0..=3`)
    /// directly from the already-fetched 64-byte node (`first_all[0..16]`),
    /// avoiding a dependent `id -> vertex` load stall and extra waterfalls.
    fn bvh_triangle_words(&mut self, first_all: &[V], kind: V) -> Vec<V> {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60 (`first_all[15]`): which
        // of its vertices barycentric I and J weigh.
        let id = first_all[15];
        let (k0, k1, k2, k3, k4, k15) = (
            k(self, 0),
            k(self, 1),
            k(self, 2),
            k(self, 3),
            k(self, 4),
            k(self, 15),
        );
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each (`0..=4`).
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut out = Vec::with_capacity(9);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let v1 = self.s.m.cmp(c, pred::EQ, vertex, k1);
            let v2 = self.s.m.cmp(c, pred::EQ, vertex, k2);
            let v3 = self.s.m.cmp(c, pred::EQ, vertex, k3);
            let v4 = self.s.m.cmp(c, pred::EQ, vertex, k4);
            for a in 0..3 {
                let w = self.s.m.select(c, v1, first_all[3 + a], first_all[a]);
                let w = self.s.m.select(c, v2, first_all[6 + a], w);
                let w = self.s.m.select(c, v3, first_all[9 + a], w);
                let w = self.s.m.select(c, v4, first_all[12 + a], w);
                out.push(w);
            }
        }
        out
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, first_all: &[V], kind: V, ray: &Ray) -> [V; 4] {
        let verts = self.bvh_triangle_words(first_all, kind);
        let c = self.cur;
        let mut p = Vec::with_capacity(3);
        for v in verts.chunks_exact(3) {
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(v[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::bvh_override_enabled;

    #[test]
    fn hw_rt_normalizes_bvh_builder_override_in_lockstep_with_shader_cache() {
        assert!(!bvh_override_enabled(false, false, true));
        assert!(!bvh_override_enabled(true, true, false));
        assert!(bvh_override_enabled(true, false, false));
        assert!(bvh_override_enabled(true, false, true));
        assert!(bvh_override_enabled(true, true, true));
    }
}
