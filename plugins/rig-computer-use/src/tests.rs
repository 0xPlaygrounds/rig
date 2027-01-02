//! What every system shares, and in `linux` and `macos` the real thing on each.

pub mod agent;
mod fox;
#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
mod macos;
mod settling;

use std::time::{Duration, Instant};

use crate::act::unchanged;
use crate::fox::{Mood, SIDE, picture};
use crate::screen::{Picture, shown_size};

/// The size of the pictures here.
const SIZE: [u32; 2] = [1280, 800];

pub fn until<T>(what: &str, mut found: impl FnMut() -> Option<T>) -> T {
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

/// The tests of a desktop tell her moods by her light: each is seen as itself and as no other, also
/// before a window with white letters, and without her there is none.
#[test]
fn a_mood_is_told_from_a_picture_of_the_screen() {
    use crate::fox::SCALE;
    use crate::screen::Picture;
    use agent::{fox, glows};

    let [wide, high] = [1280_usize, 800];
    let side = SIDE / SCALE;
    for ground in [[0x1a; 3], [0xd4, 0xd2, 0xc8], [0x4a, 0x30, 0x20]] {
        let mut screen: Vec<[u8; 4]> = (0..wide * high)
            .map(
                |at| match at % wide % 7 == 0 && at / wide % 20 < 12 && at / wide < 700 {
                    // Letters.
                    true => [255; 4],
                    false => [ground[0], ground[1], ground[2], 255],
                },
            )
            .collect();
        let show = |screen: &[[u8; 4]]| {
            Picture::new(screen.as_flattened().to_vec(), [wide as u32, high as u32])
        };
        let bare = show(&screen);
        assert_eq!(fox(&bare), None, "{ground:?}");
        for shown in Mood::ALL {
            let pixels = picture(shown);
            let pixels = pixels.as_chunks::<4>().0;
            for (y, x) in (0..side).flat_map(|y| (0..side).map(move |x| (y, x))) {
                let of = pixels.get(y * SCALE * SIDE + x * SCALE).copied();
                let at = (high - side + y) * wide + wide - side + x;
                let under = bare.pixels.as_chunks::<4>().0.get(at).copied();
                if let (Some(to), Some(of), Some(under)) = (screen.get_mut(at), of, under) {
                    *to = if of[3] == 255 { of } else { under };
                }
            }
            let seen = show(&screen);
            let told: Vec<_> = Mood::ALL
                .into_iter()
                .filter(|mood| glows(&seen, *mood))
                .collect();
            let lit = shown.light().map(|_| shown);
            assert_eq!(
                told,
                lit.into_iter().collect::<Vec<_>>(),
                "{shown:?} on {ground:?}"
            );
        }
    }
}

#[test]
fn the_fox_is_one_size_and_solid_only_where_it_is() {
    for mood in Mood::ALL {
        let pixels = picture(mood);
        assert_eq!(pixels.len(), SIDE * SIDE * 4);
        let pixels = pixels.as_chunks::<4>().0;
        assert_eq!(pixels.first(), Some(&[0; 4]), "nothing in the corner");
        let solid = pixels.iter().filter(|pixel| pixel[3] == 255).count();
        assert_eq!(solid % 16, 0, "whole dots");
        assert!((6_000..24_000).contains(&solid), "{solid}");
        // Screens want no colour stronger than its alpha.
        assert!(
            pixels
                .iter()
                .all(|[blue, green, red, alpha]| blue.max(green).max(red) <= alpha)
        );
    }
}
