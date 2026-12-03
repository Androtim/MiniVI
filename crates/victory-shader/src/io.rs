//! I/O raising (decision 0003): what a program's input registers, its
//! interpolation and its exports mean.
//!
//! Pixel shaders get the VGPRs `SPI_PS_INPUT_ADDR` enables, in a fixed
//! order (barycentrics, then position, front face...). `v_interp_p1` and
//! `v_interp_p2` (and their f16 forms) evaluate an attribute from a pair of
//! barycentrics; `v_interp_mov` reads one vertex's value. After the 32-bit
//! export patch ([`NativeProgram::patched_code`]) exports carry plain
//! 32-bit values: `mrt<n>` is render target n, `mrtz` depth, stencil and
//! sample mask, `null` nothing. A lane whose EXEC bit is clear at the
//! export that ends the program (`done`) is discarded: that export's guard
//! after structurisation.
//!
//! Vertex shaders that run as the hardware VS get the vertex id in v0, the
//! primitive id in v2 and the instance id in v3; the fetch shader loads
//! channel k of each attribute into its VGPR + k. `exp pos0` is the
//! position, `exp param<n>` the output with parameter n.
//!
//! Attributes and outputs are named by their row: a register of the
//! container's signature part.
//!
//! Compute programs get the thread id in the group in v0-v2 and the group
//! id in the SGPRs after the user data, as `COMPUTE_PGM_RSRC2` enables them.
//!
//! Mesh programs run as one NGG stage. The program computes its thread
//! index from the wave index (s3 bits 24-27) and the lane (`v_mbcnt`), and
//! its group id from v5 of the first lane (`v_readfirstlane`: the group
//! times the group size). Lane n exports vertex n (`exp pos`, `exp param`)
//! and primitive n (`exp prim`: 9-bit vertex indices at bits 0, 10, 20,
//! each with an edge flag above it, bit 31 culls); `param` entries with
//! bit 7 are per-primitive outputs. One lane sends the output counts
//! (`s_sendmsg` GS_ALLOC_REQ, m0 = vertices | primitives << 12).

use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value, operand_reads};
use crate::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};
use crate::resource::Site;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    VertexId,
    PrimitiveId,
    InstanceId,
    /// A vertex attribute the fetch shader loads.
    Attribute {
        row: u8,
        channel: u8,
    },
    /// `index` 0 is i, 1 is j (2 the pull model's w).
    Barycentric {
        kind: Barycentric,
        index: u8,
    },
    /// Pixel position channel (0-3: x, y, z, w).
    Position(u8),
    FrontFace,
    /// Sample id and other bits.
    Ancillary,
    SampleCoverage,
    FixedPosition,
    LineStipple,
    /// Compute: thread-group id component (an SGPR).
    GroupId(u8),
    /// Compute: thread id within the group, component (a VGPR).
    ThreadIdInGroup(u8),
    /// Compute: the thread-group info SGPR (wave index and count).
    GroupInfo,
    /// Mesh: v5, the group id times the group size (read as uniform).
    MeshGroup,
    /// Mesh: s3, the wave's index in the group in bits 24-27.
    MergedWaveInfo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Barycentric {
    PerspectiveSample,
    PerspectiveCenter,
    PerspectiveCentroid,
    PerspectivePullModel,
    LinearSample,
    LinearCenter,
    LinearCentroid,
}

/// The pixel input VGPRs in hardware order: one entry per
/// `SPI_PS_INPUT_ADDR` bit.
const PS_VGPRS: [(u8, Option<Barycentric>); 16] = [
    (2, Some(Barycentric::PerspectiveSample)),
    (2, Some(Barycentric::PerspectiveCenter)),
    (2, Some(Barycentric::PerspectiveCentroid)),
    (3, Some(Barycentric::PerspectivePullModel)),
    (2, Some(Barycentric::LinearSample)),
    (2, Some(Barycentric::LinearCenter)),
    (2, Some(Barycentric::LinearCentroid)),
    (1, None), // line stipple
    (1, None), // position x
    (1, None), // y
    (1, None), // z
    (1, None), // w
    (1, None), // front face
    (1, None), // ancillary
    (1, None), // sample coverage
    (1, None), // fixed-point position
];

fn ps_system(bit: usize) -> Input {
    match bit {
        7 => Input::LineStipple,
        8..=11 => Input::Position(bit as u8 - 8),
        12 => Input::FrontFace,
        13 => Input::Ancillary,
        14 => Input::SampleCoverage,
        _ => Input::FixedPosition,
    }
}

/// An attribute channel of the input signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attribute {
    pub usage: Usage,
    pub row: u8,
    pub channel: u8,
    /// The upper f16 half of the channel (packed fp16 inputs).
    pub high: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Interp {
    /// This site's result (`v_interp_p2*`) is the attribute interpolated
    /// with `barycentric`; `first` are the `v_interp_p1*` halves it
    /// completes (one per path where the compiler shares a first half).
    Interpolated {
        attribute: Attribute,
        barycentric: Barycentric,
        first: Vec<Site>,
    },
    /// One vertex's value (`v_interp_mov_f32`), as encoded: 0 for P10,
    /// 1 for P20, 2 for P0 (the provoking vertex).
    Vertex { attribute: Attribute, vertex: u8 },
    /// A half of an interpolation whose i or j is computed rather than
    /// loaded: each half evaluates as the hardware does, from the
    /// attribute's vertex values (`v_interp_p1*`: P0 + i P10, with P10 =
    /// P1 - P0; `v_interp_p2*`: its old dst + j P20, with P20 = P2 - P0).
    Weighted { attribute: Attribute },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Color(u8),
    /// Depth, stencil, sample mask (channels as `DB_SHADER_CONTROL` enables).
    Depth,
    Null,
    Position(u8),
    Param {
        usage: Usage,
        row: u8,
    },
    /// `param0` of a vertex shader without outputs: the hardware wants one
    /// parameter export regardless.
    Unread,
    /// The primitive export of a merged or mesh stage.
    Primitive,
    /// A mesh program's per-primitive output (a row of `PSG1`).
    PrimitiveParam {
        usage: Usage,
        row: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    pub site: Site,
    pub target: Target,
    /// Per channel, as the instruction enables them.
    pub values: [Option<Value>; 4],
    /// Two f16 values per dword.
    pub compressed: bool,
    /// The program's last export (for pixels: kills the lanes not in EXEC).
    pub done: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Io {
    /// Input values the hardware loads, with their meaning; other VGPRs
    /// read before written hold undefined values.
    pub inputs: Vec<(Value, Input)>,
    pub interps: Vec<(Site, Interp)>,
    pub exports: Vec<Export>,
    /// Compute: how many SGPRs the hardware initializes
    /// ([`ComputeIo::initialized_sgprs`](crate::native::ComputeIo::initialized_sgprs)).
    pub initialized_sgprs: Option<u8>,
}

/// Raises the I/O of `p`, built from `native`'s patched code. Fails for
/// stages whose stage data is not read and on constructs not covered yet.
pub fn raise(p: &Program, native: &NativeProgram) -> Result<Io, ShaderError> {
    raise_structured(p, native, None)
}

/// Raises the I/O of `p` with optional control-flow lane guards `st` so
/// dead implicit VGPR old-destination reads (e.g. a temporary register written
/// by `v_interp_p1ll_f16` and later overwritten unconditionally or only read
/// under the overwriting instruction's exact guard) do not force
/// hardware-interpolated pixel inputs into `Interp::Weighted` /
/// `AttributeAtVertex` (ported from `Bebrik229/VIctory-Ultra` `57f9202`,
/// GPL-3.0-or-later).
pub fn raise_structured(
    p: &Program,
    native: &NativeProgram,
    st: Option<&crate::structure::Structured>,
) -> Result<Io, ShaderError> {
    raise_with_halves(p, native, &std::cell::OnceCell::new(), st)
}

fn raise_with_halves<'a>(
    p: &'a Program,
    native: &NativeProgram,
    halves: &std::cell::OnceCell<Halves<'a>>,
    st: Option<&crate::structure::Structured>,
) -> Result<Io, ShaderError> {
    let unsupported = |offset, what| ShaderError::Unsupported { offset, what };
    let (loaded, ps_inputs, params) = match (&native.io, native.stage) {
        (
            StageIo::Ps {
                inputs, input_addr, ..
            },
            HwStage::Ps,
        ) => {
            // A pixel shader exports no parameters; `[]` never reaches `Unread`.
            let loaded = ps_vgprs(*input_addr)
                .into_iter()
                .map(|(r, i)| (Reg::V(u16::from(r)), i))
                .collect();
            (loaded, &inputs[..], &[][..])
        }
        (StageIo::Vs { inputs, outputs }, HwStage::Vs) => {
            let mut loaded = vec![
                (Reg::V(0), Input::VertexId),
                (Reg::V(2), Input::PrimitiveId),
                (Reg::V(3), Input::InstanceId),
            ];
            for i in inputs {
                for channel in (0..4).filter(|c| i.mask >> c & 1 != 0) {
                    let input = Input::Attribute {
                        row: i.row,
                        channel,
                    };
                    let reg = Reg::V(u16::from(i.vgpr + channel));
                    // An attribute in a system value's VGPR would be masked by
                    // the earlier system-value entry and misread as vertex,
                    // primitive, or instance id.
                    if loaded.iter().any(|l| l.0 == reg) {
                        return Err(unsupported(
                            0,
                            "a vertex attribute in the VGPR of a system value",
                        ));
                    }
                    loaded.push((reg, input));
                }
            }
            (loaded, &[][..], &outputs[..])
        }
        // Compute: thread ids in v0-v2, group ids and the group info in the
        // SGPRs after the user data.
        (StageIo::Cs(cs), HwStage::Cs) => {
            let (ids, info) = cs.system_sgprs();
            let mut loaded: Vec<(Reg, Input)> = (0..cs.thread_id_vgprs())
                .map(|c| (Reg::V(u16::from(c)), Input::ThreadIdInGroup(c)))
                .collect();
            for (c, s) in ids.into_iter().enumerate() {
                if let Some(s) = s {
                    loaded.push((Reg::S(s), Input::GroupId(c as u8)));
                }
            }
            loaded.extend(info.map(|s| (Reg::S(s), Input::GroupInfo)));
            (loaded, &[][..], &[][..])
        }
        (StageIo::Ms(ms), HwStage::Ms) => {
            // The group input, and the phis that may carry it past a join.
            let mut group: Vec<Value> = p
                .inputs
                .iter()
                .filter(|i| i.0 == Reg::V(5))
                .map(|i| i.1)
                .collect();
            // No lane is active over the EXEC-zero edge of s_cbranch_execz or
            // _execnz, the same case as a partial-EXEC write below.
            let no_lanes = |q: usize, b: usize| match (
                p.blocks[q].insts.last().map(Inst::name),
                p.blocks[q].exit,
            ) {
                (Some("s_cbranch_execz"), Exit::Branch { taken, not_taken }) => {
                    taken == b && not_taken != b
                }
                (Some("s_cbranch_execnz"), Exit::Branch { taken, not_taken }) => {
                    not_taken == b && taken != b
                }
                _ => false,
            };
            while let Some(v) = p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, k)| k.phis.iter().map(move |f| (b, f)))
                .find_map(|(b, f)| {
                    let mut args = f.args.iter().zip(&p.blocks[b].preds);
                    let carried = args.any(|(a, &q)| group.contains(a) && !no_lanes(q, b));
                    (carried && !group.contains(&f.value)).then_some(f.value)
                })
            {
                group.push(v);
            }
            // The group input holds the same value in every lane only as the
            // first lane reads it. A write to v5 reads its old value too, which
            // only lanes outside EXEC keep.
            // shortcut: writes that may keep the old v5 in active lanes
            // (v_fmac_f32's accumulator, a 16-bit half or d16 load,
            // v_writelane_b32, v_movreld_b32, DPP that skips lanes) and
            // partial-EXEC writes pass; check those too if a mesh program
            // writes v5 that way.
            let per_lane = p.blocks.iter().flat_map(|b| &b.insts).find(|i| {
                i.read(Reg::V(5)).is_some_and(|v| group.contains(&v))
                    && i.name() != "v_readfirstlane_b32"
                    && (i.write(Reg::V(5)).is_none() || operand_reads(p, i).contains(&Reg::V(5)))
            });
            if let Some(i) = per_lane {
                return Err(unsupported(
                    i.machine.offset,
                    "the mesh group input read per lane",
                ));
            }
            let loaded = vec![
                (Reg::V(5), Input::MeshGroup),
                (Reg::S(3), Input::MergedWaveInfo),
            ];
            (loaded, &[][..], &ms.outputs[..])
        }
        _ => return Err(unsupported(0, "I/O of this stage")),
    };
    let inputs: Vec<(Value, Input)> = p
        .inputs
        .iter()
        .filter_map(|&(reg, v)| loaded.iter().find(|l| l.0 == reg).map(|l| (v, l.1)))
        .collect();
    let input_of = |v: Value| inputs.iter().find(|i| i.0 == v).map(|i| i.1);
    let attribute = |inst: &Inst, attr: &Operand| match *attr {
        Operand::Attr { index, chan, high } => ps_inputs
            .iter()
            .find(|i: &&PsInput| i.attr == index)
            .map(|i| Attribute {
                usage: i.usage,
                row: i.row,
                channel: chan,
                high,
            })
            .ok_or(unsupported(
                inst.machine.offset,
                "an interpolated attribute the stage data does not list",
            )),
        _ => Err(unsupported(inst.machine.offset, "an interpolation operand")),
    };
    // A VGPR value's barycentric kind and index, if it is one as loaded.
    let barycentric = |v: Option<Value>| match v.and_then(input_of) {
        Some(Input::Barycentric { kind, index }) => Some((kind, index)),
        _ => None,
    };

    let mut io = Io {
        inputs: inputs.clone(),
        initialized_sgprs: match &native.io {
            StageIo::Cs(cs) => Some(cs.initialized_sgprs()),
            _ => None,
        },
        ..Io::default()
    };
    // Only a second interpolation half follows SSA definitions. Other
    // programs need neither index; the first pair still indexes the whole
    // program, including first halves reached through phis in later blocks.
    let mut first_halves = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let site = (b, i);
            let at = inst.machine.offset;
            let name = inst.name();
            match &inst.fields {
                Fields::Vintrp { dst, src, attr } => {
                    let attribute = attribute(inst, attr)?;
                    match (name, *src) {
                        ("v_interp_mov_f32", Operand::Const(vertex)) => {
                            io.interps
                                .push((site, Interp::Vertex { attribute, vertex }));
                        }
                        ("v_interp_p1_f32", _) => first_halves.push((site, attribute)),
                        ("v_interp_p2_f32", Operand::Vector { reg, .. }) => {
                            let Operand::Vector { reg: d, .. } = *dst else {
                                return Err(unsupported(at, "an interpolation operand"));
                            };
                            // The first half's result is this one's old dst.
                            let interp = halves
                                .get_or_init(|| Halves::new(p))
                                .pair(
                                    attr,
                                    inst.read(Reg::V(d)),
                                    inst.read(Reg::V(reg)),
                                    &barycentric,
                                )
                                .map_err(|what| unsupported(at, what))?;
                            push_pair(&mut io, site, interp, attribute);
                        }
                        _ => return Err(unsupported(at, "an interpolation form")),
                    }
                }
                Fields::Valu(v) if name.starts_with("v_interp_") => match name {
                    "v_interp_p1ll_f16" => {
                        first_halves.push((site, attribute(inst, &v.src[0])?));
                    }
                    "v_interp_p2_f16" => {
                        let attribute = attribute(inst, &v.src[0])?;
                        let read = |k: usize| match v.src.get(k) {
                            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                            _ => None,
                        };
                        let interp = halves
                            .get_or_init(|| Halves::new(p))
                            .pair(&v.src[0], read(2), read(1), &barycentric)
                            .map_err(|what| unsupported(at, what))?;
                        push_pair(&mut io, site, interp, attribute);
                    }
                    _ => return Err(unsupported(at, "an interpolation form")),
                },
                Fields::Exp {
                    target,
                    src,
                    compr,
                    done,
                    ..
                } => {
                    let target = match *target {
                        t @ 0..=7 => Target::Color(t),
                        8 => Target::Depth,
                        9 => Target::Null,
                        t @ 12..=16 => Target::Position(t - 12),
                        20 => Target::Primitive,
                        32 if params.is_empty() => Target::Unread,
                        t @ 32..=63 => {
                            // Bit 7: a mesh program's per-primitive output.
                            let o = params.iter().find(|o| o.param & 0x7F == t - 32).ok_or(
                                unsupported(at, "a parameter export the stage data does not list"),
                            )?;
                            let (usage, row) = (o.usage, o.row);
                            if o.param & 0x80 != 0 {
                                Target::PrimitiveParam { usage, row }
                            } else {
                                Target::Param { usage, row }
                            }
                        }
                        _ => return Err(unsupported(at, "an export target")),
                    };
                    let values = src.map(|s| match s {
                        Some(Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                        _ => None,
                    });
                    io.exports.push(Export {
                        site,
                        target,
                        values,
                        compressed: *compr,
                        done: *done,
                    });
                }
                _ => {}
            }
        }
    }
    if first_halves.is_empty() {
        return Ok(io);
    }
    // A loaded i/j pair normally becomes one host interpolation: its first
    // half need not be evaluated. A first half also read as data (or used
    // without a second half) must keep P0 + i * P10. Follow phi uses too,
    // without forcing ordinary pairs to read per-vertex attributes.
    let folded: std::collections::HashSet<_> = io
        .interps
        .iter()
        .filter_map(|(s, i)| matches!(i, Interp::Interpolated { .. }).then_some(*s))
        .collect();
    let opt_live = crate::emit::opt_interp_live_on();
    let used: std::collections::HashSet<_> = if opt_live {
        live_non_folded_values(p, &folded, st)
    } else {
        let mut used: std::collections::HashSet<_> = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, blk)| {
                blk.insts
                    .iter()
                    .enumerate()
                    .map(move |(i, inst)| ((b, i), inst))
            })
            .filter(|(s, _)| !folded.contains(s))
            .flat_map(|(_, inst)| inst.reads.iter().map(|r| r.1))
            .collect();
        loop {
            let before = used.len();
            for phi in p.blocks.iter().flat_map(|b| &b.phis) {
                if used.contains(&phi.value) {
                    used.extend(&phi.args);
                }
            }
            if used.len() == before {
                break;
            }
        }
        used
    };
    let reach = std::cell::OnceCell::new();
    for (site, attribute) in first_halves {
        if !io.interps.iter().any(|(s, _)| *s == site)
            && p.blocks[site.0].insts[site.1]
                .writes
                .iter()
                .any(|w| {
                    used.contains(&w.1)
                        && (!opt_live
                            || st.is_none_or(|s| {
                                reach
                                    .get_or_init(|| InterpReach::new(p, &folded, s))
                                    .value_reachable(w.1)
                            }))
                })
        {
            io.interps.push((site, Interp::Weighted { attribute }));
        }
    }
    Ok(io)
}

/// Forward ROBDD-guided witness index proving whether a folded `v_interp_p1*`
/// write can reach any real non-folded data read on at least one lane under
/// `Structured::bools` (ported from `Bebrik229/VIctory-Ultra` `57f9202`,
/// GPL-3.0-or-later).
struct InterpReach<'a> {
    p: &'a Program,
    st: &'a crate::structure::Structured,
    is_loop_header: Vec<bool>,
    inst_uses: std::collections::HashMap<Value, Vec<(Site, Reg)>>,
    phi_uses: std::collections::HashMap<Value, Vec<(usize, Value)>>,
}

impl<'a> InterpReach<'a> {
    fn new(
        p: &'a Program,
        folded: &std::collections::HashSet<Site>,
        st: &'a crate::structure::Structured,
    ) -> Self {
        let n_blks = p.blocks.len();
        let mut visited_b = vec![false; n_blks];
        let mut post = Vec::with_capacity(n_blks);
        if n_blks > 0 {
            let mut stk = vec![(0usize, 0usize)];
            visited_b[0] = true;
            while let Some(top) = stk.last_mut() {
                let (b, k) = *top;
                top.1 += 1;
                let succs: [Option<usize>; 2] = match p.blocks[b].exit {
                    Exit::Jump(t) => [Some(t), None],
                    Exit::Branch { taken, not_taken } => [Some(taken), Some(not_taken)],
                    Exit::End | Exit::Indirect => [None, None],
                };
                if let Some(&Some(s)) = succs.get(k) {
                    if !visited_b[s] {
                        visited_b[s] = true;
                        stk.push((s, 0));
                    }
                } else if k >= 2 {
                    post.push(b);
                    stk.pop();
                }
            }
        }
        post.reverse();
        let mut rpo = vec![usize::MAX; n_blks];
        for (idx, &b) in post.iter().enumerate() {
            rpo[b] = idx;
        }
        let is_loop_header: Vec<bool> = (0..n_blks)
            .map(|b| {
                rpo[b] != usize::MAX
                    && p.blocks[b]
                        .preds
                        .iter()
                        .any(|&q| rpo[q] != usize::MAX && rpo[q] >= rpo[b])
            })
            .collect();

        let mut inst_uses: std::collections::HashMap<Value, Vec<(Site, Reg)>> =
            std::collections::HashMap::new();
        let mut phi_uses: std::collections::HashMap<Value, Vec<(usize, Value)>> =
            std::collections::HashMap::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            for (i, inst) in blk.insts.iter().enumerate() {
                let site = (b, i);
                if folded.contains(&site) {
                    continue;
                }
                for &(reg, val) in &inst.reads {
                    inst_uses.entry(val).or_default().push((site, reg));
                }
            }
            for phi in &blk.phis {
                for &arg in &phi.args {
                    let entry = phi_uses.entry(arg).or_default();
                    if !entry.contains(&(b, phi.value)) {
                        entry.push((b, phi.value));
                    }
                }
            }
        }

        Self {
            p,
            st,
            is_loop_header,
            inst_uses,
            phi_uses,
        }
    }

    /// Returns `true` if `start_val` can reach a non-folded data read on at
    /// least one lane according to `st.bools.meet()`, tracking negated full
    /// overwrite guards along acyclic paths and resetting at loop headers.
    fn value_reachable(&self, start_val: Value) -> bool {
        use crate::structure::Bool;
        let mut work = std::collections::VecDeque::new();
        let mut seen = std::collections::HashSet::new();
        work.push_back((start_val, Vec::<Bool>::new()));
        seen.insert((start_val, Vec::<Bool>::new()));
        let mut steps = 0usize;

        while let Some((cur, avoided)) = work.pop_front() {
            steps += 1;
            if steps > 4096 {
                return true;
            }
            if let Some(uses) = self.inst_uses.get(&cur) {
                for &(site, reg) in uses {
                    let inst = &self.p.blocks[site.0].insts[site.1];
                    let reach = self.st.reach.get(site.0).copied().unwrap_or(Bool::TRUE);
                    let guard = self
                        .st
                        .guards
                        .get(site.0)
                        .and_then(|g| g.get(site.1))
                        .copied()
                        .flatten();
                    if is_full_vgpr_overwrite(self.p, inst, reg) {
                        // `guard == None`: every lane reaching `site` overwrites `reg`.
                        let Some(gw) = guard else {
                            continue;
                        };
                        let Some(w_out) = inst.write(reg) else {
                            return true;
                        };
                        let mut next_avoided = avoided.clone();
                        if !next_avoided.contains(&gw) {
                            if next_avoided.len() >= 8 {
                                return true;
                            }
                            next_avoided.push(gw);
                            next_avoided.sort_unstable();
                        }
                        let mut check: Vec<(Bool, bool)> =
                            next_avoided.iter().map(|&g| (g, false)).collect();
                        check.push((reach, true));
                        if !self.st.bools.meet(&check) {
                            continue;
                        }
                        if seen.insert((w_out, next_avoided.clone())) {
                            work.push_back((w_out, next_avoided));
                        }
                    } else {
                        let mut check: Vec<(Bool, bool)> =
                            avoided.iter().map(|&g| (g, false)).collect();
                        check.push((reach, true));
                        if !reads_inactive_lanes(inst)
                            && let Some(gu) = guard
                        {
                            check.push((gu, true));
                        }
                        if self.st.bools.meet(&check) {
                            return true;
                        }
                        // Even when the active-lane read is unreachable under `avoided`,
                        // a guarded write to VGPR `reg` still passes `cur` through to
                        // `w_out` on inactive (`!gw`) lanes via `select(gw, computed, cur)`.
                        if matches!(reg, Reg::V(_))
                            && let Some(gw) = guard
                            && let Some(w_out) = inst.write(reg)
                        {
                            let mut next_avoided = avoided.clone();
                            if !next_avoided.contains(&gw) {
                                if next_avoided.len() >= 8 {
                                    return true;
                                }
                                next_avoided.push(gw);
                                next_avoided.sort_unstable();
                            }
                            let mut pass_check: Vec<(Bool, bool)> =
                                next_avoided.iter().map(|&g| (g, false)).collect();
                            pass_check.push((reach, true));
                            if self.st.bools.meet(&pass_check)
                                && seen.insert((w_out, next_avoided.clone()))
                            {
                                work.push_back((w_out, next_avoided));
                            }
                        }
                    }
                }
            }
            if let Some(phis) = self.phi_uses.get(&cur) {
                for &(pb, pval) in phis {
                    let next_avoided = if self.is_loop_header[pb] {
                        Vec::new()
                    } else {
                        avoided.clone()
                    };
                    if seen.insert((pval, next_avoided.clone())) {
                        work.push_back((pval, next_avoided));
                    }
                }
            }
        }
        false
    }
}

/// Whether `inst` can read a VGPR operand from lanes outside the current EXEC
/// mask (e.g. `v_readlane_b32`, `v_readfirstlane_b32`, `v_permlane*` with
/// `fetch_inactive`, DPP, or cross-lane DS swizzle/permute), so an earlier
/// EXEC-guarded overwrite does not kill the old VGPR value for this use.
fn reads_inactive_lanes(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || matches!(name, "v_readlane_b32" | "v_readfirstlane_b32")
                || (matches!(name, "v_permlane16_b32" | "v_permlanex16_b32") && v.opsel & 1 != 0)
        }
        Fields::Ds { .. } => name.starts_with("ds_swizzle") || name.contains("permute"),
        _ => false,
    }
}

/// Whether `inst` completely overwrites all 32 bits of VGPR `reg` on every
/// active lane without reading `reg`'s prior value (so `(reg, old_val)` in
/// `inst.reads` exists solely to preserve inactive EXEC lanes).
fn is_full_vgpr_overwrite(p: &Program, inst: &Inst, reg: Reg) -> bool {
    if !matches!(reg, Reg::V(_)) || inst.write(reg).is_none() {
        return false;
    }
    if operand_reads(p, inst).contains(&reg) {
        return false;
    }
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            if v.sdwa.is_some() || v.dpp.is_some() {
                return false;
            }
            if name.starts_with("v_cvt_f16_")
                || name.starts_with("v_cvt_u16_")
                || name.starts_with("v_cvt_i16_")
                || name.starts_with("v_cvt_norm_i16_")
                || name.starts_with("v_cvt_norm_u16_")
                || name.starts_with("v_fmac_")
                || name.starts_with("v_mac_")
                || name.starts_with("v_dot")
                || name.starts_with("v_pk_fmac")
                || matches!(
                    name,
                    "v_writelane_b32"
                        | "v_movreld_b32"
                        | "v_movrelsd_b32"
                        | "v_movrelsd_2_b32"
                        | "v_swap_b32"
                        | "v_swaprel_b32"
                        | "v_interp_p2_f32"
                        | "v_permlane16_b32"
                        | "v_permlanex16_b32"
                )
            {
                return false;
            }
            name == "v_interp_p1ll_f16"
                || name.ends_with("_f32")
                || name.ends_with("_u32")
                || name.ends_with("_i32")
                || name.ends_with("_b32")
                || name.ends_with("_f64")
                || name.ends_with("_u64")
                || name.ends_with("_i64")
                || name.ends_with("_b64")
                || name.starts_with("v_cvt_f32_")
                || name.starts_with("v_cvt_u32_")
                || name.starts_with("v_cvt_i32_")
                || name.starts_with("v_cvt_pk")
                || name.starts_with("v_pack_b32")
                || name.starts_with("v_pk_")
        }
        Fields::Vintrp { .. } => matches!(name, "v_interp_p1_f32" | "v_interp_mov_f32"),
        Fields::Buffer { lds, tfe, .. } => {
            !*lds && !*tfe && !name.contains("_d16") && !name.contains("d16_")
        }
        Fields::Image { d16, tfe, .. } => {
            !*d16 && !*tfe && !name.contains("_d16") && !name.contains("d16_")
        }
        Fields::Flat { lds, .. } => !*lds && !name.contains("_d16") && !name.contains("d16_"),
        Fields::Ds { gds, .. } => !*gds && !name.contains("_d16") && !name.contains("d16_"),
        _ => false,
    }
}

/// Computes the exact set of SSA values observable as data by any non-folded
/// instruction, excluding dead implicit VGPR old-destination reads on
/// full-32-bit overwrites.
fn live_non_folded_values(
    p: &Program,
    folded: &std::collections::HashSet<Site>,
    st: Option<&crate::structure::Structured>,
) -> std::collections::HashSet<Value> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum UseGuard {
        Guard(usize, crate::structure::Bool),
        Epoch(usize, usize),
        Mixed,
    }
    fn note(
        live: &mut std::collections::HashMap<Value, UseGuard>,
        v: Value,
        g: UseGuard,
    ) -> bool {
        match live.get(&v).copied() {
            None => {
                live.insert(v, g);
                true
            }
            Some(prev) => {
                let merged = if prev == g { prev } else { UseGuard::Mixed };
                if merged != prev {
                    live.insert(v, merged);
                    true
                } else {
                    false
                }
            }
        }
    }

    let mut live: std::collections::HashMap<Value, UseGuard> = std::collections::HashMap::new();
    let mut overwrites: Vec<(Site, usize, Value, Value)> = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        let mut exec_epoch = 0usize;
        for (i, inst) in blk.insts.iter().enumerate() {
            let site = (b, i);
            let writes_exec = inst
                .writes
                .iter()
                .any(|&(r, _)| matches!(r, Reg::S(126) | Reg::S(127)));
            if !folded.contains(&site) {
                let use_g = if reads_inactive_lanes(inst) {
                    UseGuard::Mixed
                } else {
                    match st {
                        Some(s) => match s.guards.get(b).and_then(|g| g.get(i)).copied().flatten() {
                            Some(gb) => UseGuard::Guard(b, gb),
                            None => UseGuard::Mixed,
                        },
                        None => UseGuard::Epoch(b, exec_epoch),
                    }
                };
                for &(reg, val) in &inst.reads {
                    if is_full_vgpr_overwrite(p, inst, reg) {
                        if let Some(w_out) = inst.write(reg) {
                            overwrites.push((site, exec_epoch, w_out, val));
                        }
                    } else {
                        note(&mut live, val, use_g);
                        if matches!(reg, Reg::V(_))
                            && let Some(w_out) = inst.write(reg)
                        {
                            overwrites.push((site, exec_epoch, w_out, val));
                        }
                    }
                }
            }
            if writes_exec {
                exec_epoch += 1;
            }
        }
    }
    loop {
        let mut changed = false;
        for phi in p.blocks.iter().flat_map(|b| &b.phis) {
            if live.contains_key(&phi.value) {
                for &arg in &phi.args {
                    changed |= note(&mut live, arg, UseGuard::Mixed);
                }
            }
        }
        for &(site, w_epoch, w_out, v_old) in &overwrites {
            let Some(&w_guard) = live.get(&w_out) else {
                continue;
            };
            let killed = match st {
                Some(s) => match s.guards.get(site.0).and_then(|g| g.get(site.1)).copied().flatten()
                {
                    None => true,
                    Some(gw) => w_guard == UseGuard::Guard(site.0, gw),
                },
                None => w_guard == UseGuard::Epoch(site.0, w_epoch),
            };
            if !killed {
                changed |= note(&mut live, v_old, UseGuard::Mixed);
            }
        }
        if !changed {
            break;
        }
    }
    live.into_keys().collect()
}

/// The pixel input VGPRs that `addr` enables, with their meaning.
fn ps_vgprs(addr: u32) -> Vec<(u8, Input)> {
    let mut out = Vec::new();
    let mut next = 0u8;
    for (bit, &(count, kind)) in PS_VGPRS.iter().enumerate() {
        if addr >> bit & 1 == 0 {
            continue;
        }
        for index in 0..count {
            let input = match kind {
                Some(kind) => Input::Barycentric { kind, index },
                None => ps_system(bit),
            };
            out.push((next + index, input));
        }
        next += count;
    }
    out
}

/// An interpolation before its attribute is known: `barycentric` none
/// when i or j is computed.
struct Pair {
    barycentric: Option<Barycentric>,
    first: Vec<Site>,
}

impl Pair {
    fn with(self, attribute: Attribute) -> Interp {
        match self.barycentric {
            Some(barycentric) => Interp::Interpolated {
                attribute,
                barycentric,
                first: self.first,
            },
            None => Interp::Weighted { attribute },
        }
    }
}

/// Records interpolation `pair` at `site`, and its first halves too when
/// they evaluate on their own (computed barycentrics).
fn push_pair(io: &mut Io, site: Site, pair: Pair, attribute: Attribute) {
    if pair.barycentric.is_none() {
        for &f in &pair.first {
            if !io.interps.iter().any(|(s, _)| *s == f) {
                io.interps.push((f, Interp::Weighted { attribute }));
            }
        }
    }
    io.interps.push((site, pair.with(attribute)));
}

/// Finds the first halves of interpolations.
struct Halves<'a> {
    p: &'a Program,
    defs: std::collections::HashMap<Value, Site>,
    phis: std::collections::HashMap<Value, (usize, usize)>,
}

impl<'a> Halves<'a> {
    fn new(p: &'a Program) -> Self {
        let defs = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| {
                block
                    .insts
                    .iter()
                    .enumerate()
                    .flat_map(move |(i, inst)| inst.writes.iter().map(move |w| (w.1, (b, i))))
            })
            .collect();
        let phis = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| {
                block
                    .phis
                    .iter()
                    .enumerate()
                    .map(move |(i, phi)| (phi.value, (b, i)))
            })
            .collect();
        Self { p, defs, phis }
    }

    /// The interpolation whose second half reads the first half's result
    /// `acc`, the barycentric `j`, and attribute `attr`: every first half
    /// must read the same attribute channel. With j and every first half's
    /// i loaded as one kind's, the pair interpolates with that kind;
    /// otherwise each half evaluates on its own (`Interp::Weighted`).
    fn pair(
        &self,
        attr: &Operand,
        acc: Option<Value>,
        j: Option<Value>,
        barycentric: &impl Fn(Option<Value>) -> Option<(Barycentric, u8)>,
    ) -> Result<Pair, &'static str> {
        let mut first = Vec::new();
        self.sites(
            acc.ok_or("an interpolation without its first half")?,
            &mut Vec::new(),
            &mut first,
        )?;
        let mut kind = match barycentric(j) {
            Some((kind, 1)) => Some(kind),
            _ => None,
        };
        for &(b, i) in &first {
            let inst = &self.p.blocks[b].insts[i];
            let (a, i) = match &inst.fields {
                Fields::Vintrp {
                    src: Operand::Vector { reg, .. },
                    attr,
                    ..
                } if inst.name() == "v_interp_p1_f32" => (*attr, inst.read(Reg::V(*reg))),
                Fields::Valu(v) if inst.name() == "v_interp_p1ll_f16" => match v.src.get(1) {
                    Some(&Operand::Vector { reg, .. }) => (v.src[0], inst.read(Reg::V(reg))),
                    _ => return Err("an interpolation without its first half"),
                },
                _ => return Err("an interpolation without its first half"),
            };
            if a != *attr {
                return Err("interpolation halves of different attributes");
            }
            if kind.is_some_and(|k| barycentric(i) != Some((k, 0))) {
                kind = None;
            }
        }
        Ok(Pair {
            barycentric: kind,
            first,
        })
    }

    /// The instructions `v` comes from, through phis (`seen`: phis on the
    /// way; a loop back to one adds nothing).
    fn sites(
        &self,
        v: Value,
        seen: &mut Vec<Value>,
        out: &mut Vec<Site>,
    ) -> Result<(), &'static str> {
        if let Some(&site) = self.defs.get(&v) {
            if !out.contains(&site) {
                out.push(site);
            }
            return Ok(());
        }
        let &(b, i) = self
            .phis
            .get(&v)
            .ok_or("an interpolation without its first half")?;
        if !seen.contains(&v) {
            seen.push(v);
            for &a in &self.p.blocks[b].phis[i].args {
                self.sites(a, seen, out)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ExportPatch, VsInput};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn program(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::ir::build(&code, false, 256).unwrap()
    }

    fn pixel(inputs: Vec<PsInput>, input_addr: u32) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control: 0,
                patches: Vec::<ExportPatch>::new(),
            },
            code: vec![],
        }
    }

    const TEXCOORD: PsInput = PsInput {
        usage: Usage::Generic,
        row: 1,
        mask: 3,
        attr: 0,
        flat: false,
        fp16: false,
        pack2: false,
        row2: 1,
    };

    /// A vertex attribute in the VGPR of a system value (here v2, the
    /// primitive id) would alias that system value if accepted; refuse it,
    /// while attributes from v4 onward raise as before.
    #[test]
    fn an_attribute_in_a_system_values_vgpr_is_refused() {
        let vertex = |vgpr: u8| NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Vs {
                inputs: vec![VsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 1,
                    vgpr,
                }],
                outputs: vec![],
            },
            code: vec![],
        };
        let p = program(&[S_ENDPGM]);
        assert!(matches!(
            raise(&p, &vertex(2)),
            Err(ShaderError::Unsupported { what, .. }) if what.contains("system value")
        ));
        raise(&p, &vertex(4)).expect("an attribute after the system values");
    }

    #[test]
    fn interpolation_pairs_and_color_exports() {
        // Blit's pixel shader: TEXCOORD.xy from the perspective-center i/j
        // in v0/v1, then exported unconverted to MRT0.
        let p = program(&[
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0302_0102, // exp mrt0, v2, v1, v2, v3 done vm
            S_ENDPGM,
        ]);
        let io = raise(&p, &pixel(vec![TEXCOORD], 2)).unwrap();
        let input = |reg| p.inputs.iter().find(|i| i.0 == Reg::V(reg)).unwrap().1;
        let center = |index| Input::Barycentric {
            kind: Barycentric::PerspectiveCenter,
            index,
        };
        assert!(io.inputs.contains(&(input(0), center(0))));
        assert!(io.inputs.contains(&(input(1), center(1))));
        // v2 and v3 are read before written but hold nothing.
        assert!(!io.inputs.iter().any(|i| i.0 == input(3)));
        assert_eq!(
            io.interps,
            [(
                (0, 1),
                Interp::Interpolated {
                    attribute: Attribute {
                        usage: Usage::Generic,
                        row: 1,
                        channel: 0,
                        high: false
                    },
                    barycentric: Barycentric::PerspectiveCenter,
                    first: vec![(0, 0)],
                }
            )]
        );
        let [e] = &io.exports[..] else {
            panic!("{:?}", io.exports)
        };
        assert_eq!(
            (e.target, e.done, e.compressed),
            (Target::Color(0), true, false)
        );
        assert_eq!(e.values[0], p.blocks[0].insts[1].write(Reg::V(2)));
    }

    #[test]
    fn unpaired_or_unknown_interpolation_fails() {
        // p2 alone: its old dst is no p1's result.
        let lone = program(&[0xC809_0001, S_ENDPGM]); // v_interp_p2_f32 v2, v1, attr0.x
        assert!(raise(&lone, &pixel(vec![TEXCOORD], 2)).is_err());
        // attr1 is not in the stage data.
        let other = program(&[0xC808_0400, S_ENDPGM]); // v_interp_p1_f32 v2, v0, attr1.x
        assert!(raise(&other, &pixel(vec![TEXCOORD], 2)).is_err());
    }

    #[test]
    fn computed_barycentrics_evaluate_each_half() {
        // i scaled before the first half: both halves stand on their own.
        let p = program(&[
            0x1006_00F0, // v_mul_f32 v3, 0.5, v0
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            S_ENDPGM,
        ]);
        let io = raise(&p, &pixel(vec![TEXCOORD], 2)).unwrap();
        let attribute = Attribute {
            usage: Usage::Generic,
            row: 1,
            channel: 0,
            high: false,
        };
        let mut interps = io.interps.clone();
        interps.sort_by_key(|i| i.0);
        assert_eq!(
            interps,
            [
                ((0, 1), Interp::Weighted { attribute }),
                ((0, 2), Interp::Weighted { attribute }),
            ]
        );
    }

    #[test]
    fn first_halves_read_through_a_phi_keep_their_partial_values() {
        let p = program(&[
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF85_0002, // s_cbranch_scc1 -> second first half
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xBF82_0001, // s_branch -> export
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ]);
        let io = raise(&p, &pixel(vec![TEXCOORD], 2)).unwrap();
        assert_eq!(io.interps.len(), 2);
        assert!(
            io.interps
                .iter()
                .all(|(_, i)| matches!(i, Interp::Weighted { .. }))
        );
    }

    #[test]
    fn a_standalone_f16_first_half_is_weighted() {
        let p = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        let halves = std::cell::OnceCell::new();
        let io = raise_with_halves(
            &p,
            &pixel(
                vec![PsInput {
                    fp16: true,
                    ..TEXCOORD
                }],
                2,
            ),
            &halves,
            None,
        )
        .unwrap();
        assert!(halves.get().is_none());
        assert!(matches!(&io.interps[..], [(_, Interp::Weighted { .. })]));
    }

    #[test]
    fn paired_interpolation_follows_both_sides_of_a_join() {
        let p = program(&[
            0xBF06_8000, // s_cmp_eq_u32 s0, 0
            0xBF85_0002, // s_cbranch_scc1 -> second first half
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xBF82_0001, // s_branch -> second half
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ]);
        let halves = std::cell::OnceCell::new();
        let io = raise_with_halves(&p, &pixel(vec![TEXCOORD], 2), &halves, None).unwrap();
        assert!(halves.get().is_some());
        let [(_, Interp::Interpolated { first, barycentric, .. })] = &io.interps[..] else {
            panic!("{:?}", io.interps);
        };
        assert_eq!(*barycentric, Barycentric::PerspectiveCenter);
        assert_eq!(first.len(), 2);
        assert_ne!(first[0], first[1]);
        for &(b, i) in first {
            assert_eq!(p.blocks[b].insts[i].name(), "v_interp_p1_f32");
        }
        assert_eq!(io.exports.len(), 1);
    }

    #[test]
    fn compute_io_keeps_system_inputs_without_interpolation() {
        let p = program(&[0x4A00_0081, S_ENDPGM]); // v_add_nc_u32 v0, 1, v0
        let mut native = pixel(vec![], 0);
        native.stage = HwStage::Cs;
        native.io = StageIo::Cs(crate::native::ComputeIo {
            rsrc2: 4 << 1 | 1 << 7 | 1 << 8 | 1 << 10 | 2 << 11,
            threads: [8, 8, 1],
        });
        let halves = std::cell::OnceCell::new();
        let io = raise_with_halves(&p, &native, &halves, None).unwrap();
        assert!(halves.get().is_none());
        let v0 = p.inputs.iter().find(|i| i.0 == Reg::V(0)).unwrap().1;
        assert_eq!(io.inputs, [(v0, Input::ThreadIdInGroup(0))]);
        assert_eq!(io.initialized_sgprs, Some(7));
        assert!(io.interps.is_empty());
        assert!(io.exports.is_empty());
    }

    fn raise_eager(p: &Program, native: &NativeProgram) -> Result<Io, ShaderError> {
        let halves = std::cell::OnceCell::new();
        halves.get_or_init(|| Halves::new(p));
        raise_with_halves(p, native, &halves, None)
    }

    #[test]
    fn eager_and_lazy_indices_agree_for_valid_and_malformed_interpolation() {
        let p2_f16 = [0xD75A_0003, 0x040A_0200]; // v_interp_p2_f16 v3, attr0.x, v1, v2
        for (words, valid) in [
            (vec![0xC808_0000, 0xC809_0001, S_ENDPGM], true),
            (vec![0xC808_0000, p2_f16[0], p2_f16[1], S_ENDPGM], true),
            (vec![0xC809_0001, S_ENDPGM], false),
            (vec![p2_f16[0], p2_f16[1], S_ENDPGM], false),
        ] {
            let p = program(&words);
            let native = pixel(vec![TEXCOORD], 2);
            let halves = std::cell::OnceCell::new();
            let lazy = raise_with_halves(&p, &native, &halves, None);
            assert_eq!(lazy.is_ok(), valid, "{words:08X?}: {lazy:?}");
            assert_eq!(lazy, raise_eager(&p, &native));
            assert!(halves.get().is_some());
        }
    }

    #[test]
    fn mesh_inputs_and_primitive_export() {
        let mesh = |words: &[u32]| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let p = crate::ir::build(&code, true, 256).unwrap();
            let native = NativeProgram {
                stage: HwStage::Ms,
                wave64: true,
                vgprs: 256,
                layout: vec![],
                used: vec![],
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: vec![],
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code,
            };
            raise(&p, &native)
        };
        let io = mesh(&[
            0x7E04_0505, // v_readfirstlane_b32 s2, v5
            0xF800_0941,
            0x0000_0009, // exp prim, v9, off, off, off done
            S_ENDPGM,
        ])
        .unwrap();
        assert!(io.inputs.iter().any(|i| i.1 == Input::MeshGroup));
        assert_eq!(io.exports[0].target, Target::Primitive);
        // The group input is uniform only as the first lane reads it.
        assert!(mesh(&[0x7E02_0305, S_ENDPGM]).is_err()); // v_mov_b32 v1, v5
        // Also as an operand of a write to v5, or after a join.
        let per_lane: [&[u32]; 5] = [
            &[0x4A0A_0305, S_ENDPGM],              // v_add_nc_u32 v5, v5, v1
            &[0x7E0A_0D05, S_ENDPGM],              // v_cvt_f32_u32 v5, v5
            &[0xDC30_8000, 0x0500_0005, S_ENDPGM], // global_load_dword v5, v5, s[0:1]
            &[0x7E0A_CB01, S_ENDPGM],              // v_swap_b32 v5, v1
            &[
                0xBF06_8001, // s_cmp_eq_u32 s1, 0
                0xBF85_0001, // s_cbranch_scc1 -> 0xc
                0x7E0A_0280, // v_mov_b32 v5, 0
                0x7E02_0305, // 0xc: v_mov_b32 v1, v5
                S_ENDPGM,
            ],
        ];
        let accepted: Vec<_> = per_lane.iter().filter(|w| mesh(w).is_ok()).collect();
        assert!(accepted.is_empty(), "accepted: {accepted:08X?}");
        // Overwriting v5 reads the group input only for lanes outside EXEC:
        // v_mov_b32 v5, 0; v_mov_b32 v1, v5.
        assert!(mesh(&[0x7E0A_0280, 0x7E02_0305, S_ENDPGM]).is_ok());
        // Skipping that write with s_cbranch_execz is the same case: under the
        // same mask, the read sees only the 0.
        let reuse = [
            0x7E04_0505, // v_readfirstlane_b32 s2, v5
            0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            0xBF88_0001, // s_cbranch_execz -> 0x14
            0x7E0A_0280, // v_mov_b32 v5, 0
            0x88FE_067E, // 0x14: s_or_b64 exec, exec, s[6:7]
            0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
            0xBF88_0001, // s_cbranch_execz -> 0x24
            0x7E02_0305, // v_mov_b32 v1, v5
            0x88FE_067E, // 0x24: s_or_b64 exec, exec, s[6:7]
            S_ENDPGM,
        ];
        assert_eq!(mesh(&reuse).map(|_| ()), Ok(()));
    }

    #[test]
    fn pixel_vgprs_follow_the_input_address() {
        // Linear center (bit 5), then position x and y (bits 8, 9).
        let v = ps_vgprs(1 << 5 | 1 << 8 | 1 << 9);
        assert_eq!(
            v,
            [
                (
                    0,
                    Input::Barycentric {
                        kind: Barycentric::LinearCenter,
                        index: 0
                    }
                ),
                (
                    1,
                    Input::Barycentric {
                        kind: Barycentric::LinearCenter,
                        index: 1
                    }
                ),
                (2, Input::Position(0)),
                (3, Input::Position(1)),
            ]
        );
    }

    struct OptInterpLiveGuard(Option<bool>);
    impl OptInterpLiveGuard {
        fn set(val: bool) -> Self {
            Self(crate::emit::TEST_OPT_INTERP_LIVE.replace(Some(val)))
        }
    }
    impl Drop for OptInterpLiveGuard {
        fn drop(&mut self) {
            crate::emit::TEST_OPT_INTERP_LIVE.set(self.0);
        }
    }

    #[test]
    fn fp16_first_half_full_overwrite_stays_interpolated_while_partial_or_operand_stays_weighted() {
        let _guard = OptInterpLiveGuard::set(true);
        let mut attr_f16 = TEXCOORD;
        attr_f16.fp16 = true;
        // Case 1: v_interp_p1ll_f16 v2; v_interp_p2_f16 v3, ..., v2; v_cvt_f32_f16 v2, v3
        // (full 32-bit overwrite of v2): v2's p1 result is never read as data, so it stays Interpolated.
        let p_full = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7E04_1703, // v_cvt_f32_f16 v2, v3 (overwrites all 32 bits of v2)
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ]);
        let st_full = crate::structure::structure(&p_full).unwrap();
        let io_full = raise_structured(&p_full, &pixel(vec![attr_f16], 2), Some(&st_full)).unwrap();
        assert!(
            !io_full
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "full 32-bit overwrite of p1ll temp VGPR must not force Interp::Weighted: {:?}",
            io_full.interps
        );
        assert_eq!(io_full.interps.len(), 1);
        assert!(matches!(io_full.interps[0].1, Interp::Interpolated { .. }));
        // Also verify `io::raise` (no CFG structure, same-block epoch check) handles straight-line overwrite.
        let io_unstructured = raise(&p_full, &pixel(vec![attr_f16], 2)).unwrap();
        assert_eq!(io_unstructured.interps.len(), 1);
        assert!(matches!(io_unstructured.interps[0].1, Interp::Interpolated { .. }));

        // Toggling VICTORY_OPT_INTERP_LIVE=0 falls back to Interp::Weighted.
        {
            let _off = OptInterpLiveGuard::set(false);
            let io_off = raise_structured(&p_full, &pixel(vec![attr_f16], 2), Some(&st_full)).unwrap();
            assert!(
                io_off
                    .interps
                    .iter()
                    .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
                "disabling VICTORY_OPT_INTERP_LIVE must keep legacy Interp::Weighted"
            );
        }

        // Case 2: v_fma_mixlo_f16 v2 preserves high 16 bits of v2 -> MUST stay Interp::Weighted.
        let p_part = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0xCC21_0002,
            0x0A01_E503, // v_fma_mixlo_f16 v2, v3, 1.0, 0
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ]);
        let st_part = crate::structure::structure(&p_part).unwrap();
        let io_part = raise_structured(&p_part, &pixel(vec![attr_f16], 2), Some(&st_part)).unwrap();
        assert!(
            io_part
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "16-bit half-write keeping upper bits of p1ll VGPR must remain Interp::Weighted"
        );

        // Case 3: explicit operand read of v2 (`v_mov_b32 v4, v2`) -> MUST stay Interp::Weighted.
        let p_read = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0x7E08_0302, // v_mov_b32 v4, v2
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0xF800_180F,
            0x0404_0303, // exp mrt0, v3, v3, v4, v4 done vm
            S_ENDPGM,
        ]);
        let st_read = crate::structure::structure(&p_read).unwrap();
        let io_read = raise_structured(&p_read, &pixel(vec![attr_f16], 2), Some(&st_read)).unwrap();
        assert!(
            io_read
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "explicit operand read of p1ll VGPR must remain Interp::Weighted"
        );
    }

    #[test]
    fn v_permlane16_and_image_d16_keep_first_half_weighted() {
        let _guard = OptInterpLiveGuard::set(true);
        let mut attr_f16 = TEXCOORD;
        attr_f16.fp16 = true;

        // `v_permlane16_b32` with opsel & 2 == 0 preserves prior `vdst` lanes when source row/bound misses,
        // so it must NOT count as a full VGPR overwrite.
        let v_permlane16_v2 = [
            0xD400_0000 | (0x377 << 16) | 2,
            259 | (1 << 18), // dst = v2, src0 = v3 (259), src1 = s0, src2 = s1
        ];
        let p_perm = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            v_permlane16_v2[0],
            v_permlane16_v2[1],
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ]);
        assert!(
            !is_full_vgpr_overwrite(&p_perm, &p_perm.blocks[0].insts[2], Reg::V(2)),
            "v_permlane16_b32 preserves inactive lanes and must not be treated as full overwrite"
        );
        let st_perm = crate::structure::structure(&p_perm).unwrap();
        let io_perm = raise_structured(&p_perm, &pixel(vec![attr_f16], 2), Some(&st_perm)).unwrap();
        assert!(
            io_perm
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "v_permlane16_b32 reusing p1ll VGPR must remain Interp::Weighted: {:?}",
            io_perm.interps
        );

        // `image_load` with `d16` bit set keeps upper 16 bits in v2; without `d16` it overwrites all 32 bits.
        let p_img_d16 = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0xF000_0108,
            0x8002_0200, // image_load v2, v0, s[8:15] dmask:0x1 d16
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        assert!(
            !is_full_vgpr_overwrite(&p_img_d16, &p_img_d16.blocks[0].insts[2], Reg::V(2)),
            "image_load with Fields::Image.d16 must not be treated as full overwrite"
        );
        let st_d16 = crate::structure::structure(&p_img_d16).unwrap();
        let io_d16 = raise_structured(&p_img_d16, &pixel(vec![attr_f16], 2), Some(&st_d16)).unwrap();
        assert!(
            io_d16
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "image_load d16 overwriting p1ll VGPR must remain Interp::Weighted"
        );

        let p_img_f32 = program(&[
            0xD742_0002,
            0x0002_0000,
            0xD75A_0003,
            0x040A_0200,
            0xF000_0108,
            0x0002_0200, // image_load v2, v0, s[8:15] dmask:0x1 (non-d16)
            0xF800_180F,
            0x0202_0202,
            S_ENDPGM,
        ]);
        assert!(
            is_full_vgpr_overwrite(&p_img_f32, &p_img_f32.blocks[0].insts[2], Reg::V(2)),
            "non-d16 image_load v2 must be a full VGPR overwrite"
        );
    }

    #[test]
    fn complementary_exec_guards_prune_reachability_while_single_guard_keeps_weighted() {
        let _guard = OptInterpLiveGuard::set(true);
        let mut attr_f16 = TEXCOORD;
        attr_f16.fp16 = true;

        // Complementary `c` then `!c` in the same block both overwrite `v2` before `v_mov_b32 v4, v2`:
        // ROBDD check `!c & !!c` is unsat -> no lane sees p1ll's `v2`, so input stays Interpolated.
        let p_both = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // 2: v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // 3: s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // 4: v_mov_b32 v2, 0
            0x897E_067E, // 5: s_xor_b32 exec_lo, exec_lo, s6
            0x7E04_0281, // 6: v_mov_b32 v2, 1
            0x887E_067E, // 7: s_or_b32 exec_lo, exec_lo, s6
            0x7E08_0302, // 8: v_mov_b32 v4, v2
            0xF800_180F,
            0x0404_0303, // 9: exp mrt0, v3, v3, v4, v4 done vm
            S_ENDPGM,
        ]);
        let st_both = crate::structure::structure(&p_both).unwrap();
        assert!(st_both.guards[0][4].is_some() && st_both.guards[0][6].is_some());
        let io_both = raise_structured(&p_both, &pixel(vec![attr_f16], 2), Some(&st_both)).unwrap();
        assert!(
            !io_both
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "complementary guarded overwrites must eliminate Weighted: {:?}",
            io_both.interps
        );

        // Single guarded overwrite (`c` only), followed by unguarded read of `v2`:
        // `!c` lanes preserve p1ll's `v2`, so input MUST stay Weighted!
        let p_one = program(&[
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // v_mov_b32 v2, 0
            0x887E_067E, // s_or_b32 exec_lo, exec_lo, s6
            0x7E08_0302, // v_mov_b32 v4, v2
            0xF800_180F,
            0x0404_0303, // exp mrt0, v3, v3, v4, v4 done vm
            S_ENDPGM,
        ]);
        let st_one = crate::structure::structure(&p_one).unwrap();
        assert!(st_one.guards[0][4].is_some());
        let io_one = raise_structured(&p_one, &pixel(vec![attr_f16], 2), Some(&st_one)).unwrap();
        assert!(
            io_one
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "partial guarded overwrite must preserve Interp::Weighted"
        );
    }

    #[test]
    fn loop_header_resets_avoided_masks_so_loop_carried_read_keeps_weighted() {
        let _guard = OptInterpLiveGuard::set(true);
        let mut attr_f16 = TEXCOORD;
        attr_f16.fp16 = true;
        // Overwrite `v2` under `vcc_lo`, then read a loop-header phi of `v2` inside the loop
        // under the same atom `vcc_lo`: clearing `avoided` at loop headers ensures conservative
        // `Interp::Weighted` rather than pruning with stale avoided predicates across iterations.
        let p_loop = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // 2: v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // 3: s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // 4: v_mov_b32 v2, 0
            0x887E_067E, // 5: s_or_b32 exec_lo, exec_lo, s6
            // loop header (block 1):
            0xBE86_3C6A, // 6: s_and_saveexec_b32 s6, vcc_lo
            0x7E08_0302, // 7: v_mov_b32 v4, v2 (uses loop-header phi under guard `vcc_lo`)
            0x7E04_0304, // 8: v_mov_b32 v2, v4 (creates loop-carried def back to header phi)
            0x887E_067E, // 9: s_or_b32 exec_lo, exec_lo, s6
            0xBF06_8000, // 10: s_cmp_eq_u32 s0, 0
            0xBF84_FFFA, // 11: s_cbranch_scc0 -> inst 6 (-6 dwords = 0xFFFA)
            0xF800_180F,
            0x0404_0303, // exp mrt0, v3, v3, v4, v4 done vm
            S_ENDPGM,
        ]);
        let st_loop = crate::structure::structure(&p_loop).unwrap();
        assert!(p_loop.blocks.len() >= 2 && !p_loop.blocks[1].phis.is_empty());
        let io_loop = raise_structured(&p_loop, &pixel(vec![attr_f16], 2), Some(&st_loop)).unwrap();
        assert!(
            io_loop
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "loop-carried read after guarded overwrite must stay Interp::Weighted"
        );
    }

    #[test]
    fn v_cvt_f16_f32_keeps_first_half_weighted() {
        let _guard = OptInterpLiveGuard::set(true);
        let mut attr_f16 = TEXCOORD;
        attr_f16.fp16 = true;

        // `v_cvt_f16_f32 v2, v3` writes only one 16-bit half of `v2` and preserves
        // the other half of `v2` (from `v_interp_p1ll_f16`), so it must NOT count
        // as a full 32-bit overwrite even though its mnemonic ends with `_f32`.
        let p = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7E04_1503, // 2: v_cvt_f16_f32 v2, v3 (VOP1 op 0x0A, dst=v2, src0=v3)
            0xF800_180F,
            0x0202_0202, // 3: exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ]);
        assert_eq!(p.blocks[0].insts[2].name(), "v_cvt_f16_f32");
        assert!(
            !is_full_vgpr_overwrite(&p, &p.blocks[0].insts[2], Reg::V(2)),
            "v_cvt_f16_f32 writes a 16-bit half and must not be treated as a full 32-bit overwrite"
        );
        let st = crate::structure::structure(&p).unwrap();
        let io_st = raise_structured(&p, &pixel(vec![attr_f16], 2), Some(&st)).unwrap();
        assert!(
            io_st
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "v_cvt_f16_f32 preserving upper half of p1ll VGPR must keep Interp::Weighted: {:?}",
            io_st.interps
        );
        let io_unstructured = raise(&p, &pixel(vec![attr_f16], 2)).unwrap();
        assert!(
            io_unstructured
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "unstructured raise must also keep Interp::Weighted for v_cvt_f16_f32"
        );
    }

    #[test]
    fn cross_lane_inactive_reads_under_matching_guard_keep_first_half_weighted() {
        let _guard = OptInterpLiveGuard::set(true);
        let mut attr_f16 = TEXCOORD;
        attr_f16.fp16 = true;

        // Case A: `v_readlane_b32 s4, v2, 0` runs under the same EXEC guard as
        // `v_mov_b32 v2, 0`, but can read lane 0 even when lane 0 is inactive
        // (holding `v_interp_p1ll_f16`'s value).
        let p_readlane = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // 2: v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // 3: s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // 4: v_mov_b32 v2, 0
            0xD760_0004,
            0x0001_0102, // 5: v_readlane_b32 s4, v2, 0
            0x7E08_0204, // 6: v_mov_b32 v4, s4
            0x887E_067E, // 7: s_or_b32 exec_lo, exec_lo, s6
            0xF800_180F,
            0x0404_0303, // 8: exp mrt0, v3, v3, v4, v4 done vm
            S_ENDPGM,
        ]);
        assert_eq!(p_readlane.blocks[0].insts[5].name(), "v_readlane_b32");
        assert!(reads_inactive_lanes(&p_readlane.blocks[0].insts[5]));
        let st_rl = crate::structure::structure(&p_readlane).unwrap();
        assert!(st_rl.guards[0][4].is_some() && st_rl.guards[0][4] == st_rl.guards[0][5]);
        let io_rl = raise_structured(&p_readlane, &pixel(vec![attr_f16], 2), Some(&st_rl)).unwrap();
        assert!(
            io_rl
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "v_readlane_b32 under matching EXEC guard must keep Interp::Weighted: {:?}",
            io_rl.interps
        );
        let io_rl_unstructured = raise(&p_readlane, &pixel(vec![attr_f16], 2)).unwrap();
        assert!(
            io_rl_unstructured
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "unstructured raise must keep Interp::Weighted for v_readlane_b32 under same EXEC epoch"
        );

        // Case B: `v_permlane16_b32 v4, v2, s0, s1` with `opsel & 1 != 0` (`fetch_inactive`)
        // under the same EXEC guard as `v_mov_b32 v2, 0` can fetch from an inactive lane.
        let v_permlane16_fi = [
            0xD400_0000 | (0x377 << 16) | (1 << 11) | 4,
            258 | (1 << 18), // dst = v4, src0 = v2 (258), src1 = s0, src2 = s1, opsel = 1 (fetch_inactive)
        ];
        let p_perm = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // 2: v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // 3: s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // 4: v_mov_b32 v2, 0
            v_permlane16_fi[0],
            v_permlane16_fi[1], // 5: v_permlane16_b32 v4, v2, s0, s1 (fetch_inactive)
            0x887E_067E,        // 6: s_or_b32 exec_lo, exec_lo, s6
            0xF800_180F,
            0x0404_0303, // 7: exp mrt0, v3, v3, v4, v4 done vm
            S_ENDPGM,
        ]);
        assert_eq!(p_perm.blocks[0].insts[5].name(), "v_permlane16_b32");
        assert!(reads_inactive_lanes(&p_perm.blocks[0].insts[5]));
        let st_perm = crate::structure::structure(&p_perm).unwrap();
        assert!(st_perm.guards[0][4].is_some() && st_perm.guards[0][4] == st_perm.guards[0][5]);
        let io_perm = raise_structured(&p_perm, &pixel(vec![attr_f16], 2), Some(&st_perm)).unwrap();
        assert!(
            io_perm
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "v_permlane16_b32 (fetch_inactive) under matching EXEC guard must keep Interp::Weighted: {:?}",
            io_perm.interps
        );
        let io_perm_unstructured = raise(&p_perm, &pixel(vec![attr_f16], 2)).unwrap();
        assert!(
            io_perm_unstructured
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "unstructured raise must keep Interp::Weighted for v_permlane16_b32 (fetch_inactive)"
        );

        // Case C: `v_readfirstlane_b32 s4, v2` runs under the same EXEC guard as
        // `v_mov_b32 v2, 0`, but can fall back to inactive lane 0 (when EXEC == 0)
        // or read a helper lane's own value, observing `v_interp_p1ll_f16`'s `v2`.
        let p_rfl = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // 2: v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // 3: s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // 4: v_mov_b32 v2, 0
            0x7E08_0502, // 5: v_readfirstlane_b32 s4, v2
            0x7E08_0204, // 6: v_mov_b32 v4, s4
            0x887E_067E, // 7: s_or_b32 exec_lo, exec_lo, s6
            0xF800_180F,
            0x0404_0303, // 8: exp mrt0, v3, v3, v4, v4 done vm
            S_ENDPGM,
        ]);
        assert_eq!(p_rfl.blocks[0].insts[5].name(), "v_readfirstlane_b32");
        assert!(reads_inactive_lanes(&p_rfl.blocks[0].insts[5]));
        let st_rfl = crate::structure::structure(&p_rfl).unwrap();
        assert!(st_rfl.guards[0][4].is_some() && st_rfl.guards[0][4] == st_rfl.guards[0][5]);
        let io_rfl = raise_structured(&p_rfl, &pixel(vec![attr_f16], 2), Some(&st_rfl)).unwrap();
        assert!(
            io_rfl
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "v_readfirstlane_b32 under matching EXEC guard must keep Interp::Weighted: {:?}",
            io_rfl.interps
        );
        let io_rfl_unstructured = raise(&p_rfl, &pixel(vec![attr_f16], 2)).unwrap();
        assert!(
            io_rfl_unstructured
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "unstructured raise must keep Interp::Weighted for v_readfirstlane_b32 under same EXEC epoch"
        );
    }

    #[test]
    fn guarded_rmw_and_partial_write_after_guarded_overwrite_keep_first_half_weighted() {
        let _guard = OptInterpLiveGuard::set(true);
        let mut attr_f16 = TEXCOORD;
        attr_f16.fp16 = true;

        // Case A: Guarded full overwrite `v_mov_b32 v2, 0` followed by guarded RMW
        // `v_add_f32 v2, 1.0, v2` under the same EXEC guard, then post-restore `exp` of `v2`.
        // Inactive `!c` lanes preserve `v_interp_p1ll_f16`'s `v2` through both writes.
        let p_rmw = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // 2: v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // 3: s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // 4: v_mov_b32 v2, 0
            0x0604_04F2, // 5: v_add_f32 v2, 1.0, v2
            0x887E_067E, // 6: s_or_b32 exec_lo, exec_lo, s6
            0xF800_180F,
            0x0202_0303, // 7: exp mrt0, v3, v3, v2, v2 done vm
            S_ENDPGM,
        ]);
        assert_eq!(p_rmw.blocks[0].insts[5].name(), "v_add_f32");
        assert!(!is_full_vgpr_overwrite(
            &p_rmw,
            &p_rmw.blocks[0].insts[5],
            Reg::V(2)
        ));
        let st_rmw = crate::structure::structure(&p_rmw).unwrap();
        assert!(st_rmw.guards[0][4].is_some() && st_rmw.guards[0][4] == st_rmw.guards[0][5]);
        let io_rmw = raise_structured(&p_rmw, &pixel(vec![attr_f16], 2), Some(&st_rmw)).unwrap();
        assert!(
            io_rmw
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "guarded RMW after guarded overwrite must propagate inactive-lane liveness: {:?}",
            io_rmw.interps
        );
        let io_rmw_unstructured = raise(&p_rmw, &pixel(vec![attr_f16], 2)).unwrap();
        assert!(
            io_rmw_unstructured
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "unstructured raise must propagate inactive-lane liveness across guarded RMW"
        );

        // Case B: Guarded full overwrite `v_mov_b32 v2, 0` followed by guarded partial write
        // `v_cvt_f16_f32 v2, v3` under the same EXEC guard, then post-restore `exp` of `v2`.
        let p_partial = program(&[
            0xD742_0002,
            0x0002_0000, // 0: v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // 1: v_interp_p2_f16 v3, v1, attr0.x, v2
            0x7D88_0084, // 2: v_cmp_gt_u32 vcc_lo, 4, v0
            0xBE86_3C6A, // 3: s_and_saveexec_b32 s6, vcc_lo
            0x7E04_0280, // 4: v_mov_b32 v2, 0
            0x7E04_1503, // 5: v_cvt_f16_f32 v2, v3
            0x887E_067E, // 6: s_or_b32 exec_lo, exec_lo, s6
            0xF800_180F,
            0x0202_0303, // 7: exp mrt0, v3, v3, v2, v2 done vm
            S_ENDPGM,
        ]);
        assert_eq!(p_partial.blocks[0].insts[5].name(), "v_cvt_f16_f32");
        assert!(!is_full_vgpr_overwrite(
            &p_partial,
            &p_partial.blocks[0].insts[5],
            Reg::V(2)
        ));
        let st_partial = crate::structure::structure(&p_partial).unwrap();
        assert!(
            st_partial.guards[0][4].is_some()
                && st_partial.guards[0][4] == st_partial.guards[0][5]
        );
        let io_partial =
            raise_structured(&p_partial, &pixel(vec![attr_f16], 2), Some(&st_partial)).unwrap();
        assert!(
            io_partial
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "guarded partial write after guarded overwrite must propagate inactive-lane liveness: {:?}",
            io_partial.interps
        );
        let io_partial_unstructured = raise(&p_partial, &pixel(vec![attr_f16], 2)).unwrap();
        assert!(
            io_partial_unstructured
                .interps
                .iter()
                .any(|(_, i)| matches!(i, Interp::Weighted { .. })),
            "unstructured raise must propagate inactive-lane liveness across guarded partial write"
        );
    }
}
