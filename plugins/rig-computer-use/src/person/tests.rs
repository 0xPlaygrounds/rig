use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

/// Someone who let the agent begin.
fn begun(told_apart: bool) -> Person {
    let person = Person::new(told_apart, || {});
    assert!(!person.hear(false), "still putting their hands away");
    person.hear(true);
    assert_eq!(person.greet(Duration::from_secs(5)), Ok(()));
    person
}

#[test]
fn a_touch_while_the_agent_thinks_takes_the_computer_back() {
    for told_apart in [true, false] {
        let person = begun(told_apart);
        assert_eq!(person.check(), Ok(()));
        assert!(person.hear(false));
        assert!(!person.hear(false), "said once");
        assert!(person.has_taken());
        assert_eq!(person.begin(), Err(TAKEN.to_owned()));
    }
}

#[test]
fn input_while_the_agent_acts_is_theirs_only_where_its_own_is_marked() {
    let marked = begun(true);
    assert_eq!(marked.begin(), Ok(()));
    assert!(marked.hear(false));
    assert!(marked.rest().is_err());

    let unmarked = begun(false);
    assert_eq!(unmarked.begin(), Ok(()));
    assert!(!unmarked.hear(false), "it may be the agent's");
    // It never falls quiet, so someone goes on.
    assert!(unmarked.rest().is_err() && unmarked.has_taken());
}

#[test]
fn a_touch_is_told_once_however_it_is_noticed() {
    for told_apart in [true, false] {
        for acting in [true, false] {
            let told = Arc::new(AtomicU32::new(0));
            let counts = told.clone();
            let person = Person::new(told_apart, move || {
                counts.fetch_add(1, Ordering::Relaxed);
            });
            person.hear(true);
            assert_eq!(person.greet(Duration::from_secs(5)), Ok(()));
            if acting {
                assert_eq!(person.begin(), Ok(()));
            }
            person.hear(false);
            person.hear(false);
            assert!(person.rest().is_err() && person.rest().is_err());
            assert_eq!(told.load(Ordering::Relaxed), 1);
        }
    }
}

#[test]
fn letting_go_is_not_a_touch() {
    let person = begun(true);
    person.let_go();
    assert!(person.check().is_err() && !person.has_taken());
    assert!(!person.hear(false), "it is no longer the agent's to lose");
}

#[test]
fn someone_busy_is_not_interrupted() {
    let person = Arc::new(Person::new(true, || {}));
    let busy = Arc::downgrade(&person);
    let typing = thread::spawn(move || {
        while let Some(person) = busy.upgrade() {
            person.hear(false);
            thread::yield_now();
        }
    });
    assert!(person.greet(Duration::from_millis(400)).is_err());
    drop(person);
    assert!(typing.join().is_ok());
}

#[test]
fn a_long_hold_ends_with_a_touch() {
    let person = Arc::new(begun(true));
    let hand = person.clone();
    let touch = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        hand.hear(false)
    });
    let since = Instant::now();
    assert!(person.wait(Duration::from_secs(20)).is_err());
    assert!(since.elapsed() < Duration::from_secs(10));
    assert_eq!(touch.join().ok(), Some(true));
}

#[test]
fn a_desktop_that_is_late_is_no_touch_and_a_hand_that_goes_on_is() {
    for late in [true, false] {
        let person = Arc::new(begun(false));
        let desktop = Arc::downgrade(&person);
        person.ask_by(move || {
            let desktop = desktop.clone();
            thread::spawn(move || {
                // Stuck for a while, and then it does all at once.
                thread::sleep(Duration::from_millis(300));
                if let Some(person) = desktop.upgrade() {
                    if late {
                        person.hear(true);
                    }
                    person.answer();
                }
            });
        });
        assert_eq!(person.begin(), Ok(()));
        person.hear(false);
        assert_eq!(person.rest().is_ok(), late);
        assert_eq!(person.has_taken(), !late);
    }
}
