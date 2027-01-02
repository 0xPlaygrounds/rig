//! How soon a hand on the mouse stops an agent, whatever that is doing.

use std::fs;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use super::screens::Two;
use crate::desk::Place;
use crate::screen::lock;

fn now() -> f64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.unwrap_or_default().as_secs_f64()
}

/// The agent does `act` and a hand comes onto the mouse meanwhile, and stays: how much later the last of
/// the agent's input came to the window. None if it was not stopped.
fn stops(two: &Two, act: &Value) -> Option<f64> {
    let agent = two.agent();
    agent.done(json!({"action": "look"}));
    let times = two.scratch.join("green.times");
    let (touched, ended) = thread::scope(|scope| {
        let acts = scope.spawn(|| agent.does(act.clone()));
        thread::sleep(Duration::from_millis(700));
        let touched = now();
        // As `touches` has it: one that is gone at once may pass for the agent's own.
        for x in 0..100 {
            let moved = lock(&two.desktop.desk().input).move_to([300 + x, 300]);
            assert_eq!(moved, Ok(()));
            thread::sleep(Duration::from_millis(20));
        }
        (touched, acts.join().ok())
    });
    let why = ended?.err()?;
    assert!(why.contains("the user touched the mouse"), "{why}");
    // What the window still has to read of it.
    thread::sleep(Duration::from_millis(300));
    let noted = fs::read_to_string(times).unwrap_or_default();
    let last = noted.lines().filter_map(|line| line.parse::<f64>().ok());
    Some((last.fold(touched, f64::max) - touched) * 1_000.0)
}

#[test]
fn a_hand_on_the_mouse_stops_it_every_time() {
    let Some(two) = Two::start("touch") else {
        return;
    };
    let click = json!({"action": "click", "at": [500, 500]});
    let acts = [
        (
            "typing",
            json!({"action": "type", "text": "x".repeat(3_000)}),
        ),
        (
            "steps",
            json!({"action": "steps", "steps": vec![click; 10]}),
        ),
        (
            "drag",
            json!({"action": "drag", "at": [100, 100], "to": [900, 700]}),
        ),
    ];
    let rounds = std::env::var("TOUCHES").ok().and_then(|it| it.parse().ok());
    for (name, act) in acts {
        let took: Vec<_> = (0..rounds.unwrap_or(1))
            .map(|_| stops(&two, &act))
            .collect();
        println!("TOUCH {name} {took:?}");
        // A drag is never left in the middle, with the button down.
        let most = if name == "drag" { 2_000.0 } else { 1_200.0 };
        assert!(
            took.iter().all(|took| took.is_some_and(|took| took < most)),
            "{name}: {took:?}"
        );
    }
}
