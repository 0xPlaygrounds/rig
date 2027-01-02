use rig_harness_test_support::scratch_dir;

use super::*;

/// The Thor's upper screen and a laptop's.
const THOR: IVec2 = IVec2::new(1067, 600);
const LAPTOP: IVec2 = IVec2::new(1512, 945);

#[test]
fn by_default_she_sits_above_what_is_at_the_bottom_of_the_page() {
    let places = Places::open(None);
    for (size, rows) in [(THOR, 64.0), (LAPTOP, 90.0)] {
        let at = places.on(Some("DSI-1"), size);
        let feet = f64::from(size.y) - at.y - GROUND;
        assert!((rows..rows + 25.0).contains(&feet), "{feet} on {size}");
        assert!(f64::from(size.x) - at.x >= (SIDE / SCALE / 2) as f64);
    }
}

#[test]
fn she_is_back_where_she_was_put_on_each_screen() {
    let dir = scratch_dir("places");
    let file = dir.join("fox-places");
    let mut places = Places::open(Some(&file));
    assert_eq!(places.last(), None);
    places.keep("DSI-1", THOR, DVec2::new(200.0, 300.0));
    places.keep("DSI-2", LAPTOP, DVec2::new(5_000.0, -3.0));
    let places = Places::open(Some(&file));
    assert_eq!(places.last(), Some("DSI-2"));
    assert!(
        places
            .on(Some("DSI-1"), THOR)
            .distance(DVec2::new(200.0, 300.0))
            < 0.01
    );
    // The same place on it once it has another scale.
    let larger = places.on(Some("DSI-1"), THOR * 2);
    assert!(larger.distance(DVec2::new(400.0, 600.0)) < 0.01);
    assert_eq!(
        places.on(Some("DSI-2"), LAPTOP),
        DVec2::new(1512.0, 0.0),
        "never off it"
    );
    assert_eq!(
        places.on(Some("DP-1"), THOR),
        places.on(None, THOR),
        "a new one"
    );

    for bad in ["", "{", "[]", r#"{"at":{"DSI-1":[7,7]}}"#] {
        assert!(fs::write(&file, bad).is_ok());
        let places = Places::open(Some(&file));
        assert_eq!(
            places.on(Some("DSI-1"), THOR),
            places.on(None, THOR),
            "{bad}"
        );
    }
    fs::remove_dir_all(dir).ok();
}
