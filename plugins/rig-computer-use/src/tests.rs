//! What every system shares, and in `linux` and `macos` the real thing on each.

mod agent;
mod fox;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;

use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
pub use agent::keep;

use crate::act::unchanged;
use crate::fox::{Mood, picture};
use crate::screen::{Picture, shown_size};

/// The size of the pictures here.
const SIZE: [u32; 2] = [1280, 800];

fn until<T>(what: &str, mut found: impl FnMut() -> Option<T>) -> T {
    let begun = Instant::now();
    loop {
        if let Some(found) = found() {
            return found;
        }
        assert!(
            begun.elapsed() < Duration::from_secs(10),
            "waited in vain for {what}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_region_is_enlarged_to_squares_and_compared_but_for_the_mouse() {
    let black = vec![0; (SIZE[0] * SIZE[1] * 4) as usize];
    let paint = |spots: &[[u32; 2]]| {
        let mut pixels = black.clone();
        for [x, y] in spots {
            let at = ((y * SIZE[0] + x) * 4) as usize;
            pixels
                .iter_mut()
                .skip(at)
                .take(4)
                .for_each(|byte| *byte = 255);
        }
        pixels
    };
    let one = paint(&[[101, 50]]);
    let shot = Picture::new(one.clone(), SIZE);
    let (large, size, times) = shot.closer([100, 50, 2, 1]).unwrap_or_default();
    assert_eq!((size, times), ([1280, 640], 640.0));
    let white = |pixel: &[u8; 4]| pixel[0] == 255;
    let row: Vec<bool> = large
        .as_chunks::<4>()
        .0
        .iter()
        .map(white)
        .take(1280)
        .collect();
    assert!(
        row.iter()
            .enumerate()
            .all(|(x, white)| *white == (x >= 640))
    );
    assert!(shot.closer([1279, 0, 2, 1]).is_err() && shot.closer([0, 0, 0, 5]).is_err());

    let away = [[900, 700]; 2];
    let area = [90, 40, 20, 20];
    let several: Vec<[u32; 2]> = (90..110).map(|x| [x, 50]).collect();
    let several = paint(&several);
    let same = |now: &[u8], area, mice| unchanged([&black, now], SIZE, area, mice);
    assert_eq!(same(&one, area, away), Ok(true), "a speck, such as a caret");
    assert_eq!(same(&several, area, away), Ok(false));
    assert_eq!(
        same(&several, area, [[95, 45], [900, 700]]),
        Ok(true),
        "the mouse"
    );
    assert_eq!(
        same(&several, [300, 300, 9, 9], away),
        Ok(true),
        "elsewhere"
    );
}

#[test]
fn a_large_screen_is_shown_smaller_and_looked_at_closely_as_it_is() {
    assert_eq!(shown_size([1280, 800]), [1280, 800]);
    assert_eq!(shown_size([3024, 1964]), [1512, 982], "a whole factor");
    assert_eq!(shown_size([1920, 1080]), [1600, 900]);
    assert_eq!(shown_size([3840, 2160]), [1600, 900]);
    // Every other column white: grey when shown, sharp from close by.
    let pixels: Vec<u8> = (0..3024 * 4)
        .flat_map(|x| [if x % 2 == 0 { 255 } else { 0 }; 4])
        .collect();
    let screen = Picture::new(pixels, [3024, 4]);
    let (shown, size) = screen.shown();
    assert_eq!(size, [1512, 2]);
    assert!(shown.as_chunks::<4>().0.iter().all(|pixel| pixel[0] == 127));
    let (close, size, times) = screen.closer([0, 0, 1512, 2]).unwrap_or_default();
    assert_eq!((size, times), ([1512, 2], 1.0), "all of it is no closer");
    assert!(close.as_chunks::<4>().0.iter().all(|pixel| pixel[0] == 127));
    let (close, size, times) = screen.closer([0, 0, 40, 2]).unwrap_or_default();
    assert_eq!((size, times), ([1280, 64], 32.0));
    let row: Vec<u8> = close
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| pixel[0])
        .take(48)
        .collect();
    let bars: Vec<u8> = [[255; 16], [0; 16], [255; 16]].concat();
    assert_eq!(row, bars);
}

#[test]
fn the_fox_is_one_size_and_solid_only_where_it_is() {
    for mood in Mood::ALL {
        let pixels = picture(mood);
        assert_eq!(pixels.len(), 112 * 112 * 4);
        let pixels = pixels.as_chunks::<4>().0;
        assert_eq!(pixels.first(), Some(&[0; 4]), "nothing in the corner");
        let solid = pixels.iter().filter(|pixel| pixel[3] == 255).count();
        assert_eq!(solid % 16, 0, "whole dots");
        assert!((2_000..3_500).contains(&solid), "{solid}");
        // Screens want no colour stronger than its alpha.
        assert!(
            pixels
                .iter()
                .all(|[blue, green, red, alpha]| blue.max(green).max(red) <= alpha)
        );
    }
}
