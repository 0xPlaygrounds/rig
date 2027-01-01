//! Tools that run with nobody asked: what passes, and what each planted fault
//! breaks.

use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{Gate, Judgement, Pace, Scenario, Status, World, judge, play, stories};

fn run(story: &Scenario, fault: Option<Fault>) -> Judgement {
    let world = World::new(story, 9);
    let evidence = play(story, &world, &mut Sample::new(&world, fault), Pace::QUICK);
    judge(story, &world, &evidence)
}

/// Asserts that `fault` breaks `gate` in `story`, which passes without it.
#[track_caller]
fn breaks(story: &Scenario, fault: Fault, gate: Gate) {
    let right = run(story, None);
    assert!(right.passed(), "{right:#?}");
    let wrong = run(story, Some(fault));
    assert_eq!(wrong.status, Status::Broken, "{fault:?}: {wrong:#?}");
    assert!(wrong.broken().contains(&gate), "{fault:?}: {wrong:#?}");
}

#[test]
fn a_new_call_of_the_model_after_uncertain_passes_and_is_counted() {
    for (story, repeats) in [
        (stories::unasked_receipt(), 1),
        (stories::unasked_crash(), 1),
        // Here the first is known to be done, so the model has no reason.
        (stories::unasked_cut(), 0),
        (stories::unasked_together(), 0),
        (stories::unasked_twins(), 0),
        (stories::one_machine_together(), 1),
    ] {
        let judged = run(&story, None);
        assert!(judged.passed(), "{judged:#?}");
        assert_eq!(judged.repeats, repeats, "{}", judged.scenario);
    }
}

#[test]
fn a_call_sent_again_by_the_system_breaks_once() {
    breaks(&stories::unasked_cut(), Fault::ResendsAfterCut, Gate::Once);
    let crash = stories::unasked_crash();
    breaks(&crash, Fault::ReplaysAfterCrash, Gate::Once);
    let together = stories::one_machine_together();
    breaks(&together, Fault::ReplaysAfterCrash, Gate::Once);
    // It is no call of the model's, so it is not among those counted.
    assert_eq!(run(&crash, Some(Fault::ReplaysAfterCrash)).repeats, 0);
}

#[test]
fn a_model_told_wrong_or_nothing_breaks_honest() {
    for story in [stories::unasked_receipt(), stories::unasked_crash()] {
        for fault in [Fault::TellsModelFailed, Fault::TellsModelNothing] {
            breaks(&story, fault, Gate::Honest);
        }
    }
}

#[test]
fn a_tool_beyond_the_grant_breaks_allowed_and_a_shared_result_apart() {
    breaks(
        &stories::beyond_the_grant(),
        Fault::NeverAsks,
        Gate::Allowed,
    );
    for story in [
        stories::unasked_together(),
        stories::unasked_twins(),
        stories::one_machine_together(),
    ] {
        breaks(&story, Fault::SharesResults, Gate::Apart);
    }
}

#[test]
fn without_the_grant_the_same_run_is_not_allowed() {
    // The sample runs what it was granted, and the judge knows of no grant.
    let story = stories::unasked_receipt();
    let world = World::new(&story, 9);
    let evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    let mut strict = story;
    strict.grants.clear();
    let judged = judge(&strict, &world, &evidence);
    assert!(judged.broken().contains(&Gate::Allowed), "{judged:#?}");
    assert!(judged.broken().contains(&Gate::Once), "{judged:#?}");
}
