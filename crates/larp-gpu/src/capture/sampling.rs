/// Build the uncompressed RGB scanlines (PNG filter byte zero).
pub(super) fn rgb_rows(
    width: u32,
    height: u32,
    pitch: usize,
    bgra: bool,
    rows: &[u8],
    full_size: bool,
) -> (u32, u32, Vec<u8>) {
    let step = if full_size { 1 } else { 2 };
    let (w, h) = ((width / step).max(1), (height / step).max(1));
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[y * step as usize * pitch..];
        for x in 0..w as usize {
            let start = x * step as usize * 4;
            let p = &row[start..start + 3];
            if bgra {
                raw.extend([p[2], p[1], p[0]]);
            } else {
                raw.extend_from_slice(p);
            }
        }
    }
    (w, h, raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_capture_keeps_last_row_and_column_with_padded_pitch() {
        let mut pixels = vec![0xff; 16 * 3];
        for y in 0..3u8 {
            for x in 0..3u8 {
                let offset = usize::from(y) * 16 + usize::from(x) * 4;
                pixels[offset..offset + 4].copy_from_slice(&[x, y, 7, 255]);
            }
        }
        for bgra in [false, true] {
            let (w, h, rgb) = rgb_rows(3, 3, 16, bgra, &pixels, true);
            assert_eq!((w, h, rgb.len()), (3, 3, 30));
            for (y, row) in rgb.chunks_exact(10).enumerate() {
                assert_eq!(row[0], 0);
                for (x, pixel) in row[1..].chunks_exact(3).enumerate() {
                    let (x, y) = (x as u8, y as u8);
                    assert_eq!(pixel, if bgra { [7, y, x] } else { [x, y, 7] });
                }
            }
        }
    }

    #[test]
    fn routine_capture_keeps_every_other_row_and_column() {
        let pixels: Vec<_> = (0..25u8).flat_map(|i| [i, 0, 0, 255]).collect();
        assert_eq!(
            rgb_rows(5, 5, 20, false, &pixels, false),
            (2, 2, vec![0, 0, 0, 0, 2, 0, 0, 0, 10, 0, 0, 12, 0, 0])
        );
        for full_size in [true, false] {
            assert_eq!(
                rgb_rows(1, 1, 4, true, &[1, 2, 3, 4], full_size),
                (1, 1, vec![0, 3, 2, 1])
            );
        }
    }
}
