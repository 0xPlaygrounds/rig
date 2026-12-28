use std::time::Duration;

use super::Manual;
use crate::session::Clock;

#[test]
fn a_dropped_timer_leaves_the_record_of_the_others_in_the_order_they_were_asked_for() {
    let clock = Manual::default();
    let [early, late] = [1, 2].map(Duration::from_secs);
    let first = clock.wait_until(early);
    let second = clock.wait_until(late);
    // A third timer for the first one's time: dropping it takes that one off the record, not the first.
    drop(clock.wait_until(early));
    assert_eq!(clock.timers(), [early, late]);
    drop((first, second));
    assert_eq!(clock.timers(), []);
}
