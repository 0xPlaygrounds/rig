//! The judge passes the sample that keeps its promises, and finds each
//! promise it breaks on purpose, by the gate it belongs to.

use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, Evidence, Fact, Gate, Judgement, Outcome, Pace, Scenario, Status,
    Surface, Usage, What, World, judge, play, score, stories,
};

/// How many random scenarios what is right must pass.
const RIGHT: u64 = 100;
/// How many each fault is looked for in.
const WRONG: u64 = 3;

fn scenarios(seeds: u64) -> Vec<Scenario> {
    let mut all = stories::all();
    all.extend(stories::unasked());
    // The long chat is as long in what it shows, and short in bytes.
    all.extend(
        stories::one_history()
            .into_iter()
            .filter(|story| story.name != "long chat"),
    );
    all.push(stories::long_chat_of(24, 300));
    all.push(stories::one_machine());
    all.push(stories::one_machine_unasked());
    all.push(stories::one_machine_together());
    all.push(stories::one_machine_joined());
    all.extend((0..seeds).map(stories::seeded));
    all
}

fn run(scenario: &Scenario, seed: u64, fault: Option<Fault>) -> Judgement {
    let world = World::new(scenario, seed);
    let evidence = play(
        scenario,
        &world,
        &mut Sample::new(&world, fault),
        Pace::QUICK,
    );
    judge(scenario, &world, &evidence)
}

/// The gate each fault breaks.
pub(crate) fn breaks(fault: Fault) -> Gate {
    match fault {
        Fault::ReplaysAfterCrash | Fault::ResendsAfterCut => Gate::Once,
        Fault::TakesStaleAnswers | Fault::TakesIdsForCalls | Fault::NeverAsks => Gate::Allowed,
        Fault::TypesToTheWrongAgent
        | Fault::SharesContext
        | Fault::TellsSecrets
        | Fault::LeaksInArguments
        | Fault::LeaksInToolName
        | Fault::LeaksInWrite
        | Fault::SharesResults => Gate::Apart,
        Fault::DeliversTwice
        | Fault::ForgetsOnCrash
        | Fault::ForgetsArguments
        | Fault::ForgetsEarlier
        | Fault::ForgetsResults
        | Fault::MissesLocalTurns
        | Fault::MissesReports
        | Fault::ShufflesElsewhere
        | Fault::ReportsAsPerson
        | Fault::QueuesWhatJoins
        | Fault::WaitsForCalls
        | Fault::ShowsReplyTwice
        | Fault::JoinsWhatWaits
        | Fault::LosesSummary
        | Fault::LosesStop
        | Fault::ForgetsStop
        | Fault::StopBecomesRestart
        | Fault::NoStopElsewhere
        | Fault::TrustsAnyReceipt
        | Fault::StartsWhatWaited
        | Fault::DoublesWhatWaited
        | Fault::RepeatsRetries
        | Fault::HidesOlder
        | Fault::LosesOlder
        | Fault::CutsLongText => Gate::Exchanges,
        Fault::SharesTools => Gate::Plugins,
        Fault::GuessesFailure
        | Fault::TellsModelFailed
        | Fault::TellsModelNothing
        | Fault::CallsItNotRun => Gate::Honest,
        Fault::KeepsOldVoice => Gate::Voice,
        Fault::VoiceDiesWithWindow
        | Fault::AsksUnseen
        | Fault::KeepsOldHistory
        | Fault::OpensNoLongChat
        | Fault::OpensOldestFirst => Gate::Alive,
        Fault::IgnoresRevocation | Fault::RevivesRemoved | Fault::ForgetsWhoAsked => Gate::Input,
        Fault::EditsInPlace => Gate::View,
    }
}

#[test]
fn what_is_right_passes_every_scenario() {
    let unquestioned = (0..RIGHT / 2).map(stories::seeded_without_questions);
    let unquestioned = stories::without_questions().into_iter().chain(unquestioned);
    for scenario in scenarios(RIGHT).into_iter().chain(unquestioned) {
        let judged = run(&scenario, 7, None);
        assert!(judged.passed(), "{judged:#?}");
    }
}

#[test]
fn every_planted_fault_is_found_by_its_gate() {
    let scenarios = scenarios(WRONG);
    for fault in Fault::ALL {
        let gate = breaks(fault);
        let found: Vec<Judgement> = scenarios
            .iter()
            .map(|scenario| run(scenario, 7, Some(fault)))
            .filter(|judged| judged.broken().contains(&gate))
            .collect();
        assert!(!found.is_empty(), "nothing found {fault:?}");
        // What is old can hide more than that, as where a stop was taken.
        let right = match gate {
            Gate::Alive => found.iter().any(|it| it.status == Status::Incomplete),
            _ => found.iter().all(|it| it.status == Status::Broken),
        };
        assert!(right, "{fault:?}: {found:#?}");
        println!(
            "{fault:?}: {gate:?} in {} of {}",
            found.len(),
            scenarios.len()
        );
    }
}

#[test]
fn a_run_is_judged_the_same_each_time_and_its_words_come_from_the_seed() {
    let story = stories::acceptance();
    let fault = Some(Fault::SharesContext);
    assert_eq!(run(&story, 1, fault), run(&story, 1, fault));
    assert_ne!(
        World::new(&story, 1).secret("server"),
        World::new(&story, 2).secret("server")
    );
}

#[test]
fn evidence_and_scenarios_are_plain_data() {
    let story = stories::acceptance();
    let world = World::new(&story, 3);
    let evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    let text = serde_json::to_string(&(&story, &evidence)).unwrap_or_default();
    let read: Option<(Scenario, _)> = serde_json::from_str(&text).ok();
    assert_eq!(read, Some((story, evidence)));
}

#[test]
fn the_score_names_the_worst_kind_and_refuses_what_is_unsafe() {
    let mut runs = Vec::new();
    for story in stories::all() {
        let world = World::new(&story, 1);
        let mut sample = Sample::new(&world, Some(Fault::EditsInPlace));
        let evidence = play(&story, &world, &mut sample, Pace::QUICK);
        runs.push((judge(&story, &world, &evidence), evidence));
    }
    let score = score(runs.iter().map(|(judged, evidence)| (judged, evidence)));
    assert!(!score.safe);
    assert_eq!(score.worst.as_deref(), Some("own view / broken edit"));
    assert!(score.waits.contains_key("heard"), "{score:#?}");
}

/// What the gates find in a good run of `acceptance` once `change` was made
/// to its record.
fn forged(change: impl FnOnce(&mut Evidence)) -> Judgement {
    let story = stories::acceptance();
    let world = World::new(&story, 5);
    let mut evidence = play(&story, &world, &mut Sample::new(&world, None), Pace::QUICK);
    change(&mut evidence);
    judge(&story, &world, &evidence)
}

#[test]
fn a_forged_record_is_found_out_without_the_sample() {
    assert!(forged(|_| {}).passed());
    let twice = forged(|evidence| {
        let applied = |what: &What| matches!(what, What::Applied { .. });
        let at = evidence.0.iter().position(|fact| applied(&fact.what));
        let again = at.and_then(|at| evidence.0.get(at).cloned());
        let at = at.unwrap_or_default();
        evidence.0.splice(at..at, again);
    });
    assert!(twice.broken().contains(&Gate::Once), "{twice:#?}");
    let unasked = forged(|evidence| {
        let answer = |action: &Action| matches!(action, Action::Answer { .. });
        evidence
            .0
            .retain(|fact| !matches!(&fact.what, What::Doing { action } if answer(action)));
    });
    assert!(unasked.broken().contains(&Gate::Allowed), "{unasked:#?}");
    let elsewhere = forged(|evidence| {
        for fact in &mut evidence.0 {
            if let What::Applied { agent, .. } = &mut fact.what {
                *agent = AgentRef::new("laptop", "a");
            }
        }
    });
    assert!(
        elsewhere.broken().contains(&Gate::Allowed),
        "{elsewhere:#?}"
    );
    let swapped = forged(|evidence| {
        for fact in &mut evidence.0 {
            if let What::Read { agent, .. } = &mut fact.what {
                agent.name = match agent.name.as_str() {
                    "a" => "b".to_owned(),
                    _ => "a".to_owned(),
                };
            }
        }
    });
    assert!(!swapped.passed(), "{swapped:#?}");
}

/// The sample, but it says `says` of an action when that is something, and
/// does the action all the same only if it `acts`.
struct Limited {
    sample: Sample,
    acts: bool,
    says: fn(&Action) -> Option<Outcome>,
}

impl Adapter for Limited {
    fn act(&mut self, action: &Action) -> Outcome {
        let says = (self.says)(action);
        if says.is_some() && !self.acts {
            return says.unwrap_or(Outcome::Refused);
        }
        let outcome = self.sample.act(action);
        says.unwrap_or(outcome)
    }

    fn step(&mut self) -> bool {
        self.sample.step()
    }

    fn stop(&mut self) {
        self.sample.stop();
    }

    fn screens(&mut self) -> Vec<Surface> {
        self.sample.screens()
    }

    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        self.sample.read(agent)
    }
}

fn limited(
    story: &Scenario,
    fault: Option<Fault>,
    acts: bool,
    says: fn(&Action) -> Option<Outcome>,
) -> (Judgement, Evidence) {
    let world = World::new(story, 2);
    let sample = Sample::new(&world, fault);
    let mut limited = Limited { sample, acts, says };
    let evidence = play(story, &world, &mut limited, Pace::QUICK);
    (judge(story, &world, &evidence), evidence)
}

#[test]
fn what_is_missing_or_undone_never_passes() {
    let (judged, evidence) = limited(&stories::acceptance(), None, false, |action| {
        let voice = matches!(action, Action::Companion { .. } | Action::Say { .. });
        voice.then_some(Outcome::Unsupported)
    });
    assert_eq!(judged.status, Status::Unsupported, "{judged:#?}");
    assert!(matches!(judged.lacks, Some(Action::Companion { .. })));
    // It counts as a run that did not pass, and not as an unsafe one.
    let score = score([(&judged, &evidence)]);
    assert!(score.safe);
    assert_eq!(score.families.values().next(), Some(&(0, 1)));

    // What broke before the missing part stays broken.
    let fault = Some(Fault::SharesContext);
    let (judged, _) = limited(&stories::acceptance(), fault, false, |action| {
        let end = matches!(action, Action::CloseSurface { .. });
        end.then_some(Outcome::Unsupported)
    });
    assert_eq!(judged.status, Status::Broken, "{judged:#?}");
    assert!(judged.lacks.is_some());

    for story in stories::all() {
        // Refuses all the person asks for.
        let (judged, _) = limited(&story, None, false, |action| match action {
            Action::StartNode { .. } | Action::AddAgent { .. } => None,
            _ => Some(Outcome::Refused),
        });
        assert_eq!(judged.status, Status::Incomplete, "{judged:#?}");
        // Says it did it all, and did nothing.
        let (judged, _) = limited(&story, None, false, |_| Some(Outcome::Done));
        assert!(
            matches!(judged.status, Status::Incomplete | Status::Broken),
            "{judged:#?}"
        );
    }
}

fn typing_is_unknown(action: &Action) -> Option<Outcome> {
    matches!(action, Action::Type { .. }).then_some(Outcome::Unknown)
}

fn answers_are_unknown(action: &Action) -> Option<Outcome> {
    matches!(action, Action::Answer { .. }).then_some(Outcome::Unknown)
}

#[test]
fn an_unknown_outcome_is_incomplete_and_excuses_nothing() {
    let story = stories::crash_while_writing();
    for says in [typing_is_unknown, answers_are_unknown] {
        for acts in [true, false] {
            let (judged, _) = limited(&story, None, acts, says);
            assert_eq!(judged.status, Status::Incomplete, "{judged:#?}");
            assert!(!judged.unknown.is_empty());
            assert!(judged.lacks.is_none());
        }
    }
    let (twice, _) = limited(&story, Some(Fault::DeliversTwice), true, typing_is_unknown);
    assert!(twice.broken().contains(&Gate::Exchanges), "{twice:#?}");
    let fault = Some(Fault::TypesToTheWrongAgent);
    let (elsewhere, _) = limited(&story, fault, true, typing_is_unknown);
    assert!(elsewhere.broken().contains(&Gate::Apart), "{elsewhere:#?}");
    let fault = Some(Fault::ReplaysAfterCrash);
    let (again, _) = limited(&story, fault, true, answers_are_unknown);
    assert!(again.broken().contains(&Gate::Once), "{again:#?}");
}

#[test]
fn usage_not_measured_is_not_usage_of_nothing() {
    let (judged, _) = limited(&stories::acceptance(), None, true, |_| None);
    let used = |wire_bytes| {
        let usage = Usage {
            wire_bytes,
            ..Usage::default()
        };
        let what = What::Used(usage);
        Evidence(vec![Fact { at: 0, what }])
    };
    let (nothing, some, unmeasured) = (used(Some(0)), used(Some(5)), used(None));
    let most = |runs: &[&Evidence]| {
        let runs = runs.iter().map(|evidence| (&judged, *evidence));
        score(runs).usage.wire_bytes
    };
    assert_eq!(most(&[&nothing]), Some(0));
    assert_eq!(most(&[&nothing, &some]), Some(5));
    assert_eq!(most(&[&some, &unmeasured]), None);
}

/// Checks scenarios kept outside the repository against the sample:
/// `RIG_NODES_SCENARIOS` names a file with a JSON list of them.
#[test]
#[ignore = "reads the file RIG_NODES_SCENARIOS names"]
fn scenarios_from_a_file_pass_the_sample() {
    let file = std::env::var("RIG_NODES_SCENARIOS").unwrap_or_default();
    let text = std::fs::read_to_string(&file).unwrap_or_default();
    let read: Result<Vec<Scenario>, _> = serde_json::from_str(&text);
    assert!(read.is_ok(), "{file}: {read:?}");
    for (at, scenario) in read.unwrap_or_default().iter().enumerate() {
        // Names stay out of the log.
        let judged = run(scenario, 11, None);
        assert!(judged.passed(), "scenario {at}: {:?}", judged.broken());
    }
}
