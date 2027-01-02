use super::{Area, Monitor};

fn monitor(id: u32, at: [i32; 2], takes: [i32; 2]) -> Monitor {
    Monitor {
        id,
        at,
        takes,
        ..Monitor::default()
    }
}

/// Where a compositor takes the mouse that a place is given to: as far into all there is as the place is
/// into its steps.
#[cfg(target_os = "linux")]
fn lands(all: &[Monitor], on: u32, at: [u32; 2], size: [u32; 2]) -> Option<[f64; 2]> {
    let area = Area::of(all, on)?;
    let [x, y] = area.place(at, size);
    let along = |(at, of): (u32, u32), from: i32, long: i32| {
        f64::from(from) + f64::from(at) / f64::from(of) * f64::from(long)
    };
    let [left, top, wide, high] = area.all;
    Some([along(x, left, wide), along(y, top, high)])
}

#[test]
#[cfg(target_os = "linux")]
fn a_place_is_found_among_screens_wherever_they_are() {
    let laptop = || monitor(1, [0, 0], [1512, 982]);
    let near = |got: Option<[f64; 2]>, [x, y]: [f64; 2]| {
        let right =
            got.is_some_and(|[left, top]| (left - x).abs() < 1e-6 && (top - y).abs() < 1e-6);
        assert!(right, "{got:?}, not {x}, {y}");
    };
    // A laptop's own of 3024x1964 at scale 2, and one of 1920x1080 above it, from 96 further left.
    let both = [laptop(), monitor(2, [-96, -1080], [1920, 1080])];
    let area = Area::of(&both, 1).map(|area| area.all);
    assert_eq!(area, Some([-96, -1080, 1920, 2062]));
    near(lands(&both, 1, [0, 0], [1512, 982]), [0.0, 0.0]);
    near(lands(&both, 1, [1511, 981], [1512, 982]), [1511.0, 981.0]);
    near(lands(&both, 2, [0, 0], [1600, 900]), [-96.0, -1080.0]);
    // Its picture is smaller than it is, so a place can be between two of its points.
    near(lands(&both, 2, [1, 1], [1600, 900]), [-94.8, -1078.8]);
    near(lands(&both, 2, [1599, 899], [1600, 900]), [1822.8, -1.2]);

    // At a scale of 1.5 the same screen takes up 1280x720.
    let fractional = [laptop(), monitor(2, [-96, -720], [1280, 720])];
    near(
        lands(&fractional, 2, [1599, 1], [1600, 900]),
        [1183.2, -719.2],
    );
    near(lands(&fractional, 1, [7, 9], [1512, 982]), [7.0, 9.0]);
    // And turned, 1080x1920.
    let turned = [laptop(), monitor(2, [1512, -500], [1080, 1920])];
    near(
        lands(&turned, 2, [899, 1599], [900, 1600]),
        [2590.8, 1418.8],
    );
    near(lands(&turned, 1, [0, 981], [1512, 982]), [0.0, 981.0]);
}

#[test]
fn a_screen_says_where_it_is_from_another() {
    let (low, high) = (
        monitor(1, [0, 0], [1512, 982]),
        monitor(2, [-96, -1080], [1920, 1080]),
    );
    assert_eq!((high.beside(&low), low.beside(&high)), ("above", "below"));
    let right = monitor(3, [1512, -200], [1080, 1920]);
    assert_eq!(right.beside(&low), "to the right");
    assert_eq!(low.beside(&right), "to the left");
    // Nobody told what it takes up.
    assert_eq!(Area::of(&[monitor(1, [0, 0], [0, 0])], 1), None);
}
