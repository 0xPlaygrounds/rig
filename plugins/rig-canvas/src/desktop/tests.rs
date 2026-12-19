use super::*;

fn close(a: Vec2, b: Vec2) -> bool {
    (a - b).abs().max_element() < 1e-3
}

#[test]
fn desktop_pixels_map_into_the_letterboxed_image() {
    let wide = LogicalRect {
        left: 10.,
        top: 20.,
        width: 400.,
        height: 100.,
    };
    let tall = LogicalRect {
        width: 100.,
        height: 400.,
        ..wide
    };
    for (area, size) in [
        (wide, [1280, 800]),
        (tall, [1280, 800]),
        (wide, [3, 1]),
        (tall, [1, 7]),
    ] {
        let shown = fitted(area, size);
        // The image keeps its aspect, fills one side, and is centred on the other.
        let aspect = size[0] as f32 / size[1] as f32;
        assert!((shown.width / shown.height - aspect).abs() < 1e-3);
        assert!(
            (shown.width - area.width).abs() < 1e-3 || (shown.height - area.height).abs() < 1e-3
        );
        let gaps = [
            shown.left - area.left,
            area.left + area.width - shown.left - shown.width,
            shown.top - area.top,
            area.top + area.height - shown.top - shown.height,
        ];
        assert!(gaps.iter().all(|g| *g > -1e-3), "{gaps:?}");
        assert!((gaps[0] - gaps[1]).abs() < 1e-3 && (gaps[2] - gaps[3]).abs() < 1e-3);

        // Every pixel lands inside the image, in order, corners at half a pixel in.
        let [w, h] = size;
        let corner = |x, y| locate(area, size, [x, y]);
        let (px_w, px_h) = (shown.width / w as f32, shown.height / h as f32);
        let first = corner(0, 0);
        let last = corner(w - 1, h - 1);
        assert!(
            first.is_some_and(|p| close(
                p,
                Vec2::new(shown.left + px_w / 2., shown.top + px_h / 2.)
            ))
        );
        assert!(last.is_some_and(|p| close(
            p,
            Vec2::new(
                shown.left + shown.width - px_w / 2.,
                shown.top + shown.height - px_h / 2.
            )
        )));
        if w > 1 {
            assert!(
                corner(0, 0)
                    .zip(corner(1, 0))
                    .is_some_and(|(a, b)| a.x < b.x)
            );
        }
        assert_eq!(corner(w, 0), None);
        assert_eq!(corner(0, h), None);
    }
}
