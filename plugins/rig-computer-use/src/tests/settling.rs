//! When a screen has answered. These wait far longer than the pauses they make: a busy machine may
//! take its time between two lines.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::screen::{Screen, Wait};

const SIZE: [u32; 2] = [320, 200];
const PATIENT: Wait = Wait {
    answer: Duration::from_secs(5),
    still: Duration::from_secs(1),
};

/// Shows a picture all of one grey.
fn show(screen: &Screen, shade: u8) {
    screen.show(vec![shade; (SIZE[0] * SIZE[1] * 4) as usize], SIZE);
}

fn screen() -> Arc<Screen> {
    let screen = Arc::new(Screen::default());
    show(&screen, 0);
    screen
}

#[test]
fn an_agent_gets_what_came_last_before_it_held_still() {
    let screen = screen();
    let (shows, done) = (screen.clone(), Instant::now());
    thread::spawn(move || {
        for shade in [10, 20, 30] {
            thread::sleep(Duration::from_millis(50));
            show(&shows, shade);
        }
    });
    let shot = screen.shot(1, done, PATIENT);
    assert!(shot.is_ok_and(|shot| shot.count == 4 && shot.pixels.first() == Some(&30)));
    assert!(done.elapsed() >= Duration::from_millis(1_150), "too soon");
}

#[test]
fn what_does_not_answer_is_told_by_its_picture_and_not_made_again() {
    let screen = screen();
    let first = screen.shot(0, Instant::now(), Wait::SHORT).ok();
    let done = Instant::now();
    let again = screen.shot(1, done, Wait::SHORT).ok();
    assert!(done.elapsed() >= Wait::SHORT.answer, "it may yet");
    let same = first.zip(again);
    assert!(same.is_some_and(|(a, b)| Arc::ptr_eq(&a, &b) && b.count == 1));
}

#[test]
fn a_moment_that_passed_already_is_not_waited_for_again() {
    let screen = screen();
    let done = Instant::now();
    show(&screen, 10);
    thread::sleep(PATIENT.still + Duration::from_millis(100));
    let since = Instant::now();
    let settled = screen.settled(1, done, PATIENT);
    assert!(settled.is_ok_and(|picture| picture.count == 2));
    assert!(since.elapsed() < PATIENT.still / 2);
}

#[test]
fn what_may_load_a_page_is_given_longer() {
    let screen = screen();
    let picture = screen.picture().unwrap_or_default();
    let done = Instant::now();
    // To answer, and to hold still once it did.
    for (since, more) in [(1, 400), (0, 80)] {
        let [short, long] = [Wait::SHORT, Wait::LONG].map(|wait| wait.until(&picture, since, done));
        assert_eq!(long - short, Duration::from_millis(more));
    }
    let later = done + Duration::from_secs(60);
    let until = Wait::SHORT.until(&picture, 0, later);
    assert_eq!(until - later, Wait::SHORT.still, "from the end of the act");
}
