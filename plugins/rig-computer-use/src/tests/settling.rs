//! When a screen has answered, by a screen that is told what to show.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::screen::Screen;

const SIZE: [u32; 2] = [320, 200];

/// A picture all of one grey.
fn grey(shade: u8) -> Vec<u8> {
    vec![shade; (SIZE[0] * SIZE[1] * 4) as usize]
}

/// A screen that shows one picture, and then more, each so many ms after `done`.
fn screen(later: &'static [(u64, u8)]) -> (Arc<Screen>, Instant) {
    let screen = Arc::new(Screen::default());
    screen.show(grey(0), SIZE);
    let (shows, done) = (screen.clone(), Instant::now());
    thread::spawn(move || {
        for (at, shade) in later {
            let at = Duration::from_millis(*at);
            thread::sleep(at.saturating_sub(done.elapsed()));
            shows.show(grey(*shade), SIZE);
        }
    });
    (screen, done)
}

#[test]
fn an_agent_gets_what_came_last_before_it_held_still() {
    let (screen, done) = screen(&[(60, 10), (120, 20), (180, 30)]);
    let shot = screen.shot(1, done);
    assert!(shot.is_ok_and(|shot| shot.count == 4 && shot.pixels.first() == Some(&30)));
    assert!(done.elapsed() >= Duration::from_millis(280), "too soon");
}

#[test]
fn what_does_not_answer_is_told_by_its_picture_and_not_made_again() {
    let (screen, _) = screen(&[]);
    let first = screen.shot(0, Instant::now()).ok();
    let done = Instant::now();
    let again = screen.shot(1, done).ok();
    assert!(done.elapsed() >= Duration::from_millis(380), "it may yet");
    let same = first
        .zip(again)
        .is_some_and(|(a, b)| Arc::ptr_eq(&a, &b) && b.count == 1);
    assert!(same);
}

#[test]
fn a_moment_that_passed_already_is_not_waited_for_again() {
    let (screen, done) = screen(&[(1, 10)]);
    thread::sleep(Duration::from_millis(400));
    let since = Instant::now();
    assert!(
        screen
            .settled(1, done)
            .is_ok_and(|picture| picture.count == 2)
    );
    assert!(since.elapsed() < Duration::from_millis(60));
}
