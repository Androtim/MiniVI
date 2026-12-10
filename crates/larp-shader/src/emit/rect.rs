//! The geometry shader that completes the console's rectangle lists (list
//! topology 17, pipeline topology type 19). A rectangle comes as three
//! vertices, three corners of a screen-aligned rectangle; the hardware
//! draws the whole rectangle and continues every vertex shader output
//! linearly into the fourth corner. The host has no such topology: the
//! draw goes out as a triangle list with this shader behind the translated
//! vertex shader, so vertex counts, vertex numbers, indices and indirect
//! arguments stay the title's, and each rectangle arrives here as one
//! triangle.
//!
//! Which vertex is the corner between the other two varies:
//! the title's full-screen rectangles come as top left, bottom left, bottom
//! right (the second), its tiled lighting as top left, bottom left, top
//! right (the first). The corner is the vertex that shares x with one of
//! the others and y with the other; the fourth vertex lies opposite it,
//! `a + b - corner` for the position and every float output. That holds
//! for three vertices with one positive w (then it is the same in clip
//! space and on the screen, whatever the interpolation mode); three that
//! differ in w, or are not such corners, stay the triangle they make.
//!
//! The strip keeps the diagonal through the first input and the winding
//! of both halves. Its flat values are copied from the first input.
//! Pixel shaders using barycentrics or per-vertex inputs keep the two
//! separate triangles since those shaders observe the vertex order.
//!
//! shortcut: that the console takes a rectangle's flat values from its
//! first vertex follows from the hardware's provoking-vertex setting for
//! triangles; it is not measured on a rectangle.

use super::bitcode::{Attr, Bin, Term, V, pred};
use super::container::SigElement;
use super::shader::{Geometry, Shader};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

const STRIP_VERTICES: u32 = 4;
const TRIANGLE_VERTICES: u32 = 6;

/// The scalars a geometry shader may emit per invocation (vertices times
/// output components).
const MAX_SCALARS: u32 = 1024;

/// The geometry shader (a DXIL container) for rectangle lists drawn with
/// the translated vertex shader `vs` and, if the pipeline has one, the
/// translated pixel shader `ps` (both as [`super::HostShader::dxil`]). Its
/// inputs and outputs are the vertex shader's outputs, register for
/// register, so it links with both. A pixel shader that declares a
/// primitive id gets the rectangle's number, which the host leaves to the
/// geometry stage when there is one.
pub fn rect_list_gs(vs: &[u8], ps: Option<&[u8]>) -> Result<Vec<u8>, ShaderError> {
    let sig = |c: &Container<'_>, fourcc| -> Result<Vec<SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let outputs = sig(&Container::parse(vs)?, FourCC::OSG1)?;
    let (wanted, vertex_order) = match ps {
        Some(ps) => {
            let ps = Container::parse(ps)?;
            let mut wanted = sig(&ps, FourCC::ISG1)?;
            if let Some(modes) = ps
                .part(FourCC::PSV0)
                .and_then(|p| super::psv_interps(p.data, true))
            {
                for e in &mut wanted {
                    if let Some(row) = e.row {
                        e.interp = modes.get(&(true, row, e.col, 0)).copied().unwrap_or(0);
                    }
                }
            }
            // D3D_SHADER_REQUIRES_BARYCENTRICS covers AttributeAtVertex
            // even when the shader has no SV_Barycentrics input.
            let vertex_order = wanted.iter().any(|e| e.kind == 28)
                || ps.part(FourCC::SFI0).is_some_and(|p| {
                    crate::dxbc::u32_at(p.data, 0).is_ok_and(|flags| flags & 0x2_0000 != 0)
                });
            (wanted, vertex_order)
        }
        None => (Vec::new(), false),
    };
    build(outputs, &wanted, vertex_order)
}

/// [`rect_list_gs`] from the vertex shader's outputs and the pixel
/// shader's inputs.
fn build(
    mut outputs: Vec<SigElement>,
    ps_inputs: &[SigElement],
    vertex_order: bool,
) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if outputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported("a rectangle list output without a register"));
    }
    let Some(position) = outputs
        .iter()
        .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    else {
        return Err(unsupported(
            "a rectangle list without a four-component position",
        ));
    };
    for e in &mut outputs {
        // Interpolation as `emit_program` declares a vertex shader's
        // outputs; a geometry shader's inputs carry the same modes.
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    let mut s = Shader::new(false);
    let max_vertices = if vertex_order {
        TRIANGLE_VERTICES
    } else {
        STRIP_VERTICES
    };
    s.geometry = Some(Geometry { max_vertices });
    s.inputs = outputs.clone();
    // The primitive id the pixel shader declares, as one more output.
    let wanted = ps_inputs
        .iter()
        .find(|e| e.kind == 10 && e.row.is_some())
        .filter(|_| !outputs.iter().any(|o| o.kind == 10));
    let primitive = match wanted {
        Some(e) => {
            // Alone in its columns, and in a row of constant elements.
            let clash = outputs.iter().any(|o| {
                let overlap = o.col < e.col + e.cols && e.col < o.col + o.cols;
                o.row == e.row && (o.interp != 1 || overlap)
            });
            if clash {
                return Err(unsupported(
                    "a rectangle list whose primitive id shares a register with a vertex output",
                ));
            }
            outputs.push(SigElement {
                interp: 1,
                usage: (1 << e.cols) - 1,
                ..e.clone()
            });
            Some(outputs.len() - 1)
        }
        None => None,
    };
    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * max_vertices > MAX_SCALARS {
        return Err(unsupported(
            "a rectangle list with more output components than a geometry shader emits",
        ));
    }
    s.outputs = outputs;
    let b = s.entry;

    // Every input of the three vertices: [element][column][vertex].
    let mut corners: Vec<Vec<[V; 3]>> = Vec::new();
    for id in 0..s.inputs.len() {
        let mut columns = Vec::new();
        for col in 0..s.inputs[id].cols {
            columns.push([0, 1, 2].map(|vertex| load(&mut s, id, col, vertex)));
        }
        corners.push(columns);
    }

    // One positive w, and no two vertices in one place.
    let (x, y, w) = (
        corners[position][0],
        corners[position][1],
        corners[position][3],
    );
    let zero = s.m.f32(0);
    let mut plain = s.m.cmp(b, pred::OGT, w[0], zero);
    for &other in &w[1..] {
        let one_w = same(&mut s, other, w[0]);
        plain = both(&mut s, plain, one_w);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (same_x, same_y) = (same(&mut s, x[i], x[j]), same(&mut s, y[i], y[j]));
        let together = both(&mut s, same_x, same_y);
        let apart = not(&mut s, together);
        plain = both(&mut s, plain, apart);
    }
    // corner[i]: vertex i is the corner between the other two (the first
    // that shares x with one of them and y with the other).
    let mut corner = [s.m.bool(false); 3];
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let (xa, yc) = (same(&mut s, x[i], x[a]), same(&mut s, y[i], y[c]));
        let (xc, ya) = (same(&mut s, x[i], x[c]), same(&mut s, y[i], y[a]));
        let (one, other) = (both(&mut s, xa, yc), both(&mut s, xc, ya));
        let shares = either(&mut s, one, other);
        let mut here = both(&mut s, shares, plain);
        for &found in &corner[..i] {
            let earlier = not(&mut s, found);
            here = both(&mut s, here, earlier);
        }
        corner[i] = here;
    }
    let first_two = either(&mut s, corner[0], corner[1]);
    let is_rect = either(&mut s, first_two, corner[2]);

    // What the emitted vertices carry: [element][column][vertex].
    let mut emitted: Vec<Vec<[V; 6]>> = Vec::new();
    for (id, columns) in corners.iter().enumerate() {
        let input = &s.inputs[id];
        let float = input.comp == 9;
        let flat = !float
            || ps_inputs.iter().any(|e| {
                e.interp == 1 && input.name.eq_ignore_ascii_case(&e.name) && input.index == e.index
            });
        let mut out = Vec::new();
        for &[p0, p1, p2] in columns {
            if !vertex_order && flat {
                out.push([p0; 6]);
                continue;
            }
            // The fourth vertex: `a + b - corner`. Integers (flat), and
            // three vertices without a corner, keep the first vertex's
            // value; the second triangle of the latter is then empty.
            let mut fourth = p0;
            if float {
                for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
                    .into_iter()
                    .enumerate()
                {
                    let sum = s.m.bin(b, Bin::Add, a, c);
                    let opposite = s.m.bin(b, Bin::Sub, sum, at);
                    fourth = s.m.select(b, corner[k], opposite, fourth);
                }
            }
            if vertex_order {
                // Corner first: (v0, v1, v3), (v0, v3, v2). Second: (v0, v1,
                // v2), (v0, v2, v3). Third: (v0, v1, v2), (v0, v3, v1).
                let third = s.m.select(b, corner[0], fourth, p2);
                let fifth = s.m.select(b, corner[1], p2, fourth);
                let sixth = s.m.select(b, corner[0], p2, p1);
                let sixth = s.m.select(b, corner[1], fourth, sixth);
                out.push([p0, p1, third, p0, fifth, sixth]);
            } else {
                let [a, c, d, e] =
                    strip_vertices([p0, p1, p2, fourth], corner, first_two, |k, x, y| {
                        s.m.select(b, k, x, y)
                    });
                out.push([a, c, d, e, p0, p0]);
            }
        }
        emitted.push(out);
    }

    // The rectangle's number: the triangle's, three vertices a rectangle.
    let mut number = None;
    if let Some(id) = primitive {
        let n = s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]);
        number = Some((id, n));
    }
    let stream = s.m.i8(0);
    let mut block = b;
    for vertex in 0..max_vertices as usize {
        if !vertex_order && vertex == 3 {
            block = s.m.new_block();
        }
        for (id, columns) in emitted.iter().enumerate() {
            let name = if s.outputs[id].comp == 9 {
                "storeOutput.f32"
            } else {
                "storeOutput.i32"
            };
            for (col, values) in columns.iter().enumerate() {
                let args = [
                    s.m.i32(id as u32),
                    s.m.i32(0),
                    s.m.i8(col as u8),
                    values[vertex],
                ];
                s.op(block, name, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        if let Some((id, n)) = number {
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(0), n];
            s.op(block, "storeOutput.i32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.op(block, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
        if vertex_order && vertex == 2 {
            s.op(block, "cutStream", Attr::NoUnwind, s.t.void, 98, &[stream]);
        }
    }
    if vertex_order {
        s.m.terminate(b, Term::Ret);
    } else {
        let end = s.m.new_block();
        s.m.terminate(b, Term::CondBr(is_rect, block, end));
        s.m.terminate(block, Term::Br(end));
        s.m.terminate(end, Term::Ret);
    }
    Ok(s.finish())
}

/// D3D orders a strip as (0, 1, 2), (1, 3, 2). Keep the same
/// diagonal and oriented triangles as the cut version for each corner.
fn strip_vertices<T: Copy, C: Copy>(
    [p0, p1, p2, fourth]: [T; 4],
    [c0, c1, c2]: [C; 3],
    first_two: C,
    mut select: impl FnMut(C, T, T) -> T,
) -> [T; 4] {
    let first = select(c2, p2, p0);
    let first = select(first_two, p1, first);
    let second = select(c2, p0, p1);
    let second = select(c1, p2, second);
    let second = select(c0, fourth, second);
    let third = select(c2, p1, p2);
    let third = select(first_two, p0, third);
    [first, second, third, select(c0, p2, fourth)]
}

/// Column `col` of input `id` at vertex `vertex` of the triangle.
fn load(s: &mut Shader, id: usize, col: u8, vertex: u32) -> V {
    let (name, ty) = if s.inputs[id].comp == 9 {
        ("loadInput.f32", s.t.f32)
    } else {
        ("loadInput.i32", s.t.i32)
    };
    let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), s.m.i32(vertex)];
    let entry = s.entry;
    s.op(entry, name, Attr::ReadNone, ty, 4, &args)
}

/// Two floats are equal.
fn same(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.cmp(entry, pred::OEQ, a, b)
}

fn both(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.bin(entry, Bin::And, a, b)
}

fn either(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.bin(entry, Bin::Or, a, b)
}

fn not(s: &mut Shader, a: V) -> V {
    let (entry, on) = (s.entry, s.m.bool(true));
    s.m.bin(entry, Bin::Xor, a, on)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_keeps_the_same_faces_and_winding_for_each_corner() {
        let old = [
            [[0, 1, 3], [0, 3, 2]],
            [[0, 1, 2], [0, 2, 3]],
            [[0, 1, 2], [0, 3, 1]],
        ];
        let select = |condition, a, b| if condition { a } else { b };
        let face = |points: [[i32; 2]; 4], [i, j, k]: [usize; 3]| {
            let ([a, b], [c, d], [e, f]) = (points[i], points[j], points[k]);
            (c - a) * (f - b) - (d - b) * (e - a)
        };
        for k in 0..3 {
            let [a, b, c, d] =
                strip_vertices([0, 1, 2, 3], [k == 0, k == 1, k == 2], k != 2, select);
            let strip = [[a, b, c], [b, d, c]];
            for (strip_face, old_face) in strip.into_iter().zip(old[k]) {
                let [i, j, l] = old_face;
                assert!([[i, j, l], [j, l, i], [l, i, j]].contains(&strip_face));
            }
            for ccw in [false, true] {
                let mut points = [[0, 0]; 4];
                points[(k + 1) % 3] = [1, 0];
                points[(k + 2) % 3] = [0, 1];
                points[3] = [1, 1];
                if ccw {
                    for [_, y] in &mut points {
                        *y = -*y;
                    }
                }
                assert_eq!(
                    strip.map(|t| face(points, t)),
                    [if ccw { -1 } else { 1 }; 2]
                );
                // Since the same values sit at the same position on both
                // faces, interpolated values also agree after the rotation.
                let values = points.map(|[x, y]| 11 + 3 * x - 5 * y);
                assert_eq!(
                    strip.map(|t| t.map(|i| values[i]).iter().sum::<i32>()),
                    old[k].map(|t| t.map(|i| values[i]).iter().sum::<i32>())
                );
            }
        }
        let [a, b, c, _] = strip_vertices([0, 1, 2, 3], [false; 3], false, select);
        assert_eq!([a, b, c], [0, 1, 2]);
    }

    #[test]
    fn rectangle_geometry_declares_four_vertices_and_validates() {
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let flat = SigElement {
            name: "COLOR".into(),
            index: 0,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(1),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let mut validator = super::super::validator::Validator::default_path()
            .map(|path| super::super::validator::Validator::load(Some(&path)).unwrap());
        for (vertex_order, count) in [(false, 4u16), (true, 6)] {
            let mut shader =
                build(vec![position.clone(), flat.clone()], &[], vertex_order).unwrap();
            let container = Container::parse(&shader).unwrap();
            let psv = container.part(FourCC::PSV0).unwrap().data;
            assert_eq!(&psv[30..32], &count.to_le_bytes());
            if let Some(validator) = &mut validator {
                validator.validate(&mut shader).unwrap();
            }
        }
    }
}
