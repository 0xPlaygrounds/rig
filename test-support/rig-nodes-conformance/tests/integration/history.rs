//! One history for every window, a busy agent, a removed machine and a power
//! cut: what passes, and the fault each scenario is there for.

use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, CallStatus, Evidence, Fact, Gate, Judgement, Pace, Scenario, Status, Step, Until, What,
    World, judge, play, stories,
};

fn run(story: &Scenario, fault: Option<Fault>) -> Judgement {
    let world = World::new(story, 12);
    let evidence = play(story, &world, &mut Sample::new(&world, fault), Pace::QUICK);
    judge(story, &world, &evidence)
}

/// The long chat, as many messages and fewer bytes.
fn short_bytes() -> Scenario {
    stories::long_chat_of(24, 300)
}

#[test]
fn each_scenario_passes_and_finds_its_fault() {
    for (story, fault, gate) in [
        (
            stories::typed_at_the_machine(),
            Fault::MissesLocalTurns,
            Gate::Exchanges,
        ),
        (
            stories::typed_at_the_machine(),
            Fault::ShufflesElsewhere,
            Gate::Exchanges,
        ),
        (stories::reported(), Fault::MissesReports, Gate::Exchanges),
        (stories::reported(), Fault::ReportsAsPerson, Gate::Exchanges),
        (stories::compacted(), Fault::LosesSummary, Gate::Exchanges),
        (stories::joined(), Fault::QueuesWhatJoins, Gate::Exchanges),
        (stories::joined(), Fault::WaitsForCalls, Gate::Exchanges),
        // Being woken later excuses no reply that is there twice.
        (stories::joined(), Fault::ShowsReplyTwice, Gate::Exchanges),
        (stories::waited(), Fault::JoinsWhatWaits, Gate::Exchanges),
        (stories::removed(), Fault::RevivesRemoved, Gate::Input),
        (stories::power_cut(), Fault::CallsItNotRun, Gate::Honest),
        (stories::stopped(), Fault::LosesStop, Gate::Exchanges),
        (stories::stopped(), Fault::ForgetsStop, Gate::Exchanges),
        (
            stories::stopped(),
            Fault::StopBecomesRestart,
            Gate::Exchanges,
        ),
        (stories::stopped(), Fault::NoStopElsewhere, Gate::Exchanges),
        (
            stories::waiting_at_two(),
            Fault::TrustsAnyReceipt,
            Gate::Exchanges,
        ),
        (
            stories::waiting_at_two(),
            Fault::RepeatsRetries,
            Gate::Exchanges,
        ),
        (
            stories::waiting_at_two(),
            Fault::StartsWhatWaited,
            Gate::Exchanges,
        ),
        (
            stories::waiting_at_two(),
            Fault::DoublesWhatWaited,
            Gate::Exchanges,
        ),
        (
            stories::removed_after_restart(),
            Fault::ForgetsWhoAsked,
            Gate::Input,
        ),
        (short_bytes(), Fault::HidesOlder, Gate::Exchanges),
        (short_bytes(), Fault::LosesOlder, Gate::Exchanges),
        (short_bytes(), Fault::CutsLongText, Gate::Exchanges),
    ] {
        let right = run(&story, None);
        assert!(right.passed(), "{right:#?}");
        let wrong = run(&story, Some(fault));
        assert_eq!(wrong.status, Status::Broken, "{fault:?}: {wrong:#?}");
        assert!(wrong.broken().contains(&gate), "{fault:?}: {wrong:#?}");
    }
}

#[test]
fn a_story_without_questions_asks_and_answers_nothing() {
    let all = stories::without_questions();
    assert_eq!(
        all.first().map(|story| story.name.as_str()),
        Some("acceptance, no questions")
    );
    for story in all.iter().chain([&stories::seeded_without_questions(3)]) {
        let asks = story.steps.iter().any(|step| {
            matches!(
                step,
                Step::Wait(Until::Asked { .. }) | Step::Do(Action::Answer { .. })
            )
        });
        assert!(!asks, "{}", story.name);
        let calls = story
            .exchanges
            .values()
            .flat_map(|exchange| &exchange.calls);
        for call in calls {
            let granted = story.grants.iter().any(|grant| grant.tool == call.tool);
            assert!(granted, "{}: {}", story.name, call.tool);
        }
        let judged = run(story, None);
        assert!(judged.passed(), "{judged:#?}");
    }
}

#[test]
fn a_window_that_is_old_or_does_not_open_is_incomplete() {
    for (story, fault, what) in [
        (
            stories::restarted_unseen(),
            Fault::KeepsOldHistory,
            "is behind terminal",
        ),
        (short_bytes(), Fault::OpensNoLongChat, "is not live"),
        (
            short_bytes(),
            Fault::OpensOldestFirst,
            "window is live without",
        ),
    ] {
        let right = run(&story, None);
        assert!(right.passed(), "{right:#?}");
        let wrong = run(&story, Some(fault));
        assert_eq!(wrong.status, Status::Incomplete, "{fault:?}: {wrong:#?}");
        let mut findings = wrong.findings.iter();
        assert!(
            findings.any(|finding| finding.what.contains(what)),
            "{fault:?}: {wrong:#?}"
        );
    }
}

#[test]
fn a_chat_longer_than_one_reply_passes_at_its_full_length() {
    let judged = run(&stories::long_chat(), None);
    assert!(judged.passed(), "{:#?}", judged.findings);
}

/// A held call, a typed message, its answer, then the release: the model is
/// asked with the message while the call runs, and again once it ended.
#[test]
fn a_call_in_the_background_wakes_the_model_which_says_something_new() {
    let story = stories::joined();
    let world = World::new(&story, 13);
    let evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    let judged = judge(&story, &world, &evidence);
    assert!(judged.passed(), "{judged:#?}");
    let order: Vec<&str> = evidence
        .0
        .iter()
        .filter_map(|fact| match &fact.what {
            What::Asked { .. } => Some("asked"),
            What::Applied { .. } => Some("applied"),
            _ => None,
        })
        .collect();
    assert_eq!(order, ["asked", "asked", "applied", "asked"]);
}

/// `waiting at two`, right but for what `change` makes of its record. It gets the
/// place where `end b` begins to be sent, where that is over, and where the model
/// is asked with it.
fn waited(change: impl FnOnce(&World, &mut Evidence, [usize; 3])) -> Judgement {
    let story = stories::waiting_at_two();
    let world = World::new(&story, 14);
    let mut evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    let sends = |action: &Action| matches!(action, Action::Type { text, .. } if text == "end b");
    let new = world.token("said end b");
    let place = |found: &dyn Fn(&What) -> bool| evidence.0.iter().position(|it| found(&it.what));
    let places = [
        place(&|what| matches!(what, What::Doing { action } if sends(action))),
        place(&|what| matches!(what, What::Did { action, .. } if sends(action))),
        place(&|what| matches!(what, What::Asked { request, .. } if request.raw.contains(&new))),
    ];
    let places = places.map(Option::unwrap_or_default);
    assert!(
        places.is_sorted() && places.first() > Some(&0),
        "{places:?}"
    );
    change(&world, &mut evidence, places);
    judge(&story, &world, &evidence)
}

/// The model is asked while the receipt of the new message is on its way back.
#[test]
fn a_model_asked_before_the_receipt_is_no_start_by_itself() {
    let judged = waited(|_, evidence, [_, did, asked]| {
        let receipt = evidence.0.remove(did);
        // Behind the request and its reply.
        evidence.0.insert(asked + 1, receipt);
    });
    assert!(judged.passed(), "{judged:#?}");
}

/// What waited is asked about alone, just before the new message is sent, and as
/// it is on its way.
#[test]
fn a_start_by_itself_is_found_however_close_the_new_message_is() {
    for while_sent in [false, true] {
        let judged = waited(|world, evidence, [doing, _, asked]| {
            let new = world.token("said end b");
            let mut alone = evidence.0.get(asked).cloned();
            if let Some(Fact {
                what: What::Asked { request, .. },
                ..
            }) = &mut alone
            {
                request.messages.retain(|said| !said.text.contains(&new));
                request.raw = request.raw.replace(&new, "");
            }
            let at = doing + usize::from(while_sent);
            evidence.0.splice(at..at, alone);
        });
        assert!(judged.broken().contains(&Gate::Exchanges), "{judged:#?}");
        let mut findings = judged.findings.iter();
        assert!(
            findings.any(|finding| finding.what.contains("late b waited as")),
            "{judged:#?}"
        );
    }
}

/// A window elsewhere says that a message was taken only once its call is held. It
/// was in the request that made the call, and waits for nothing.
#[test]
fn a_message_that_made_the_call_does_not_wait_for_it() {
    let mut stories = stories::without_questions();
    stories.retain(|story| story.name == "blink, no questions");
    assert_eq!(stories.len(), 1);
    for story in stories {
        let world = World::new(&story, 15);
        let mut evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
        let typed = |what: &What| matches!(what, What::Did { action: Action::Type { text, .. }, .. } if text == "typed");
        let did = evidence.0.iter().position(|fact| typed(&fact.what));
        let mut facts = evidence.0.iter();
        let came = facts.position(|fact| matches!(fact.what, What::Arrived { .. }));
        assert!(did.is_some() && did < came, "{did:?} {came:?}");
        if let (Some(did), Some(came)) = (did, came) {
            let receipt = evidence.0.remove(did);
            evidence.0.insert(came, receipt);
        }
        let judged = judge(&story, &world, &evidence);
        assert!(judged.passed(), "{judged:#?}");
    }
}

/// A window that has a call as done and, in another place, as running still.
#[test]
fn a_row_that_outlives_its_call_is_found() {
    let story = stories::joined();
    let world = World::new(&story, 16);
    let mut evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    let last = evidence.0.iter_mut().rev();
    let mut last = last.filter_map(|fact| match &mut fact.what {
        What::Seen(surfaces) => Some(surfaces),
        _ => None,
    });
    let mut stale = 0;
    for surface in last.next().into_iter().flatten() {
        let Some(mut row) = surface.calls.first().cloned() else {
            continue;
        };
        assert_eq!(row.status, CallStatus::Done);
        row.status = CallStatus::Running;
        surface.calls.insert(0, row);
        stale += 1;
    }
    assert!(stale > 0, "no window has the call");
    let judged = judge(&story, &world, &evidence);
    let mut findings = judged.findings.iter();
    let found = findings.any(|it| it.what.contains("as it stands: Some(Running)"));
    assert!(found && !judged.passed(), "{judged:#?}");
}
