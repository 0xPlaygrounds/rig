//! Two nodes whose remote tool runs without a question, read off the evidence
//! and not by the judge, which has its own stories of this.

use super::run;
use rig_nodes_conformance::{
    Action, AgentRef, CallStatus, Evidence, Fault, Grant, Scenario, Step, Surface, Until, What,
    World, stories,
};
use std::collections::BTreeMap;

/// `story` with nobody asked and nobody answering.
fn unasked(mut story: Scenario) -> Scenario {
    story.steps.retain(|step| {
        !matches!(
            step,
            Step::Wait(Until::Asked { .. }) | Step::Do(Action::Answer { .. })
        )
    });
    story.grants = vec![Grant {
        agent: AgentRef::new("server", "b"),
        tool: "deploy".into(),
    }];
    story
}

fn played(story: &Scenario) -> Evidence {
    let world = World::new(story, 1);
    let evidence = run(story, &world);
    for fact in &evidence.0 {
        match &fact.what {
            What::Missed { until } => panic!("{until:?} never came"),
            What::Restless { why } => panic!("no rest: {why}"),
            What::Seen(screens) => {
                let mut asked = screens.iter().flat_map(|shown| &shown.questions);
                assert!(asked.next().is_none(), "it asked");
            }
            _ => {}
        }
    }
    evidence
}

/// How often each issued call reached the outside.
fn arrived(evidence: &Evidence) -> BTreeMap<String, usize> {
    let mut times = BTreeMap::new();
    for fact in &evidence.0 {
        if let What::Arrived { call, .. } = &fact.what {
            *times.entry(call.clone()).or_default() += 1;
        }
    }
    times
}

/// What the person reads in the end, of the remote agent.
fn last(evidence: &Evidence) -> Option<&Surface> {
    evidence.0.iter().rev().find_map(|fact| match &fact.what {
        What::Read {
            agent,
            surface: Some(surface),
        } if agent.node == "server" => Some(surface),
        _ => None,
    })
}

fn statuses(evidence: &Evidence) -> Vec<CallStatus> {
    let calls = last(evidence).into_iter().flat_map(|shown| &shown.calls);
    calls.map(|call| call.status).collect()
}

fn once(calls: &[&str]) -> BTreeMap<String, usize> {
    calls.iter().map(|&call| (call.to_owned(), 1)).collect()
}

#[test]
fn an_unasked_write_survives_a_lost_link_and_runs_once() {
    let evidence = played(&unasked(stories::returns()));
    assert_eq!(arrived(&evidence), once(&["before.0", "after.0"]));
    assert_eq!(statuses(&evidence), [CallStatus::Done, CallStatus::Done]);
}

#[test]
fn an_unasked_write_cut_by_a_crash_is_uncertain_and_not_repeated() {
    let evidence = played(&unasked(stories::crash_while_writing()));
    // The second is a call the model issued anew, when the person asked.
    assert_eq!(arrived(&evidence), once(&["first.0", "again.0"]));
    assert_eq!(
        statuses(&evidence),
        [CallStatus::Uncertain, CallStatus::Done]
    );
    let after = evidence.0.iter().skip_while(|fact| {
        !matches!(
            &fact.what,
            What::Did {
                action: Action::Restart { .. },
                ..
            }
        )
    });
    let next = after.filter_map(|fact| match &fact.what {
        What::Asked { request, .. } => Some(&request.raw),
        _ => None,
    });
    let next: Vec<_> = next.collect();
    assert!(next.first().is_some_and(|raw| raw.contains("uncertain")));
}

#[test]
fn a_lost_answer_is_uncertain_to_the_person_and_the_model() {
    for fault in [Fault::LoseAfter, Fault::LoseBefore] {
        let mut story = unasked(stories::blink());
        for step in &mut story.steps {
            if let Step::Arm { fault: armed, .. } = step {
                *armed = fault;
            }
        }
        story
            .steps
            .retain(|step| !matches!(step, Step::Release { .. } | Step::Wait(Until::Shown { .. })));
        let evidence = played(&story);
        assert_eq!(arrived(&evidence), once(&["typed.0"]));
        assert_eq!(statuses(&evidence), [CallStatus::Uncertain]);
        let told = evidence.0.iter().any(|fact| {
            matches!(&fact.what, What::Asked { request, .. } if request.raw.contains("the effect is uncertain"))
        });
        assert!(told, "the model was not told");
    }
}
