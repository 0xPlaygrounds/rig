use super::*;
use crate::screen::Screen;

#[test]
fn the_picture_keeps_its_shape_and_leaves_room_for_the_terminal() {
    for (width, height) in [
        (1512.0, 982.0),
        (800.0, 1200.0),
        (3000.0, 500.0),
        (400.0, 400.0),
    ] {
        let (direction, w, h) = layout(width, height);
        assert!((w / h - 1.6).abs() < 0.001, "{width}x{height}: {w}x{h}");
        assert!(w <= width && h <= height, "{width}x{height}: {w}x{h}");
        let left = if direction == FlexDirection::Row {
            width - w
        } else {
            height - h
        };
        assert!(
            left >= width.min(height) / 2.0,
            "{width}x{height}: {left} left"
        );
    }
}

#[test]
fn another_agents_picture_is_another_one_with_the_same_count() {
    let [mine, theirs] = [1, 2].map(|shade| {
        let screen = Screen::default();
        screen.show(vec![shade; 4], [1, 1]);
        screen.picture().unwrap_or_default()
    });
    assert_eq!((mine.count, theirs.count), (1, 1));
    let live = Live {
        image: Handle::default(),
        pixels: mine.pixels.clone(),
    };
    assert!(live.shows(&mine));
    assert!(!live.shows(&theirs));
}
