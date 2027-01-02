use super::{Acted, Driver, Real, Window, Words};
use crate::scenario::{Action, AgentRef, CallStatus};
use crate::stories;
use crate::world::World;

/// A driver of nothing.
struct Nothing;

impl Driver for Nothing {
    fn act(&mut self, _: &Action) -> Acted {
        Acted::Did
    }
    fn working(&mut self) -> bool {
        false
    }
    fn windows(&mut self) -> Vec<Window> {
        Vec::new()
    }
    fn whole(&mut self, _: &AgentRef) -> Option<Window> {
        None
    }
    fn stops(&mut self, _: &AgentRef) -> Option<usize> {
        None
    }
    fn stop(&mut self) {}
}

/// Rig's terminal has no word for a call that has not started. Its page has one,
/// and what stands below a call is never passed over.
#[test]
fn a_call_with_no_word_has_not_started_in_a_terminal_alone() {
    let story = stories::joined();
    let world = World::new(&story, 31);
    let real = Real::new(&world, Nothing, Words::RIG, std::time::Duration::ZERO);
    let command = format!("nodes-port write 'ship' '{}'", world.payload("long.0"));
    let result = format!("   {}", world.result("ship"));
    let stands = |lines: &[&str]| {
        let window = Window {
            name: "terminal".to_owned(),
            agent: AgentRef::new("server", "b"),
            text: lines.iter().map(|line| (*line).to_owned()).collect(),
            revision: 0,
            rehearsed: Vec::new(),
        };
        let calls = real.surface(window).calls;
        calls.iter().map(|call| call.status).collect::<Vec<_>>()
    };
    let terminal = format!(" $ {command}");
    assert_eq!(stands(&[&terminal]), [CallStatus::Waiting]);
    assert_eq!(stands(&[&terminal, "", "   idle"]), [CallStatus::Waiting]);
    let running = format!("{terminal} · running");
    assert_eq!(stands(&[&running]), [CallStatus::Running]);
    assert_eq!(stands(&[&terminal, &result]), [CallStatus::Done]);
    assert_eq!(stands(&[&terminal, "   hm"]), [CallStatus::Unclear]);
    let killed = format!("{terminal} · killed");
    assert_eq!(stands(&[&killed]), [CallStatus::Unclear]);
    // A call in the background has a row of its own too, which says no more of it.
    let noted = "   Not finished yet. This call continues in the background.";
    let row = |clock: &str, heard: &str| format!(" shell {clock} · {heard}{command}");
    let still = row("1m02s", "no output yet · ");
    let goes_on = [CallStatus::Running, CallStatus::Running];
    assert_eq!(stands(&[&terminal, noted, "› q", &still]), goes_on);
    assert_eq!(
        stands(&[&row("3s", "1s ago: hm · ")]),
        [CallStatus::Running]
    );
    assert_eq!(stands(&[&row("not started", "")]), [CallStatus::Waiting]);
    // It hides nothing of what stands with the call, or of its end.
    let hides = [CallStatus::Running, CallStatus::Unclear];
    assert_eq!(stands(&[&terminal, "   hm", &still]), hides);
    let stays = [CallStatus::Running, CallStatus::Done];
    assert_eq!(stands(&[&terminal, &result, &still]), stays);
    assert_eq!(stands(&[&row("soon", "hm · ")]), [CallStatus::Unclear]);
    let page = format!("shell {command}");
    assert_eq!(stands(&[&page]), [CallStatus::Unclear]);
}
