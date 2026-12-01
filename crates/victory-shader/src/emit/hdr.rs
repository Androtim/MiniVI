//! Pixel HDR output clamping and constant code-table offset helpers, a
//! child module of [`super`] so it shares [`Lower`]'s state.

use super::{Attr, Bin, CODE, Lower, Source, V, Why, pred};

/// `VICTORY_CODE_TABLE_PRIVATE=1`: keep program constant tables inside the
/// shader as an internal constant array instead of reading from [`super::shader::SLOT_CODE_TABLE`].
fn code_table_private() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CODE_TABLE_PRIVATE").is_some_and(|v| v == "1"))
}

/// Whether pixel float colour outputs are held to the console's HDR range
/// `[-65024, 65024]` (`VICTORY_HDR_CLAMP=0`: off).
fn hdr_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HDR_CLAMP").is_none_or(|v| v != "0"))
}

const HDR_MAX: f32 = 65024.0;

/// Where a program's constant table starts in its code: where its
/// instructions end, unless a load at a fixed offset reads below that (then
/// at `lowest`, the lowest offset any load or descriptor names). The
/// program's constants follow its instructions, and a load at a computed
/// offset reads them, not instruction bytes.
pub(in super::super) fn code_table_start(
    p: &crate::ir::Program,
    addresses: &[&crate::resource::Address],
    lowest: u32,
) -> u32 {
    let code_end = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .map(|i| i.machine.offset + 4 * i.machine.words.len())
        .max()
        .unwrap_or(0) as u32;
    let fixed_below = addresses
        .iter()
        .any(|a| a.dynamic.is_none() && a.offset < code_end);
    if fixed_below {
        lowest
    } else {
        lowest.max(code_end & !3)
    }
}

impl<'a> Lower<'a> {
    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    pub(super) fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let addresses: Vec<&crate::resource::Address> = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| &s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .collect();
                let lowest = addresses
                    .iter()
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                let first = code_table_start(self.x.p, &addresses, lowest);
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let g = if code_table_private() {
                    let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                    let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                    let init = self.s.m.aggregate(arr, &elems);
                    self.s.m.constant_global("code", init)
                } else {
                    let h = self.s.root_srv_handle(super::super::shader::SLOT_CODE_TABLE);
                    self.code_words = words.clone();
                    h
                };
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        if !self.code_words.is_empty() {
            let at = self.s.m.bin(c, Bin::Shl, index, two);
            let (iu, one, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(1), self.s.m.i32(4));
            let ret = self.s.t.res_ret;
            let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[g, at, iu, one, align]);
            let x = self.s.m.extract(c, r, 0);
            return Ok(self.as_int(x));
        }
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// Holds a pixel float colour output to `[-65024, 65024]` and scrubs
    /// `NaN` to `0.0` (`VICTORY_HDR_CLAMP`).
    /// Prevents >65504 values from becoming `+Inf` in 16-bit float host targets
    /// (which tonemapping turns into black blobs or glitter) and prevents NaN
    /// inputs from blowing out to `+65024.0` white spikes.
    pub(super) fn clamp_hdr(&mut self, f: V) -> V {
        if !hdr_clamp() {
            return f;
        }
        let c = self.cur;
        let zero = self.s.m.f32(0.0f32.to_bits());
        let min = self.s.m.f32((-HDR_MAX).to_bits());
        let max = self.s.m.f32(HDR_MAX.to_bits());
        let lo = self.binary(35, f, min); // FMax
        let hi = self.binary(36, lo, max); // FMin
        let nan = self.is_nan_f32(f);
        self.s.m.select(c, nan, zero, hi)
    }
}
