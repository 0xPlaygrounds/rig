//! When a message reaches the model: the acceptance scenarios A to J of
//! delivery, played as written. A plugin of the test's own sends what the
//! kit has no act for, so this names kernel types.

use std::path::Path;

use rig_harness::prelude::*;

use super::{Asked, Kit, Reply, Run, json};

const RECEIPT: &str = "Not finished yet";

/// Makes the first report of a background call a steer.
fn hurries(app: &mut App) {
    let hurry = |mut messages: Query<&mut Incoming, Added<Admitted>>, mut done: Local<bool>| {
        for mut message in &mut messages {
            if !*done && message.text().starts_with("Background call") {
                message.mode = DeliveryMode::Steer;
                *done = true;
            }
        }
    };
    app.add_systems(AgentPass, hurry.in_set(PrepareSystems::Input));
}

/// Lets each turn a crash cut short carry on.
fn carries_on(app: &mut App) {
    let carry_on = |turns: Query<Entity, (With<TurnOf>, With<Restored>, Without<CarryOn>)>,
                    mut commands: Commands| {
        for turn in &turns {
            commands.entity(turn).insert(CarryOn);
        }
    };
    app.add_systems(AgentPass, carry_on.in_set(Stage::Gate));
}

fn grep(query: &str) -> Reply {
    Reply::calls("grep", json!({ "query": query }))
}

fn requests(run: &Run) -> usize {
    run.asked("own").len()
}

/// `texts` stand in `asked` in this order, each once.
#[track_caller]
fn in_order(asked: &Asked, texts: &[&str]) {
    for text in texts {
        assert_eq!(asked.count(text), 1, "{text} in {asked:#?}");
    }
    for pair in texts.windows(2) {
        let [first, second] = pair else { continue };
        assert!(asked.before(first, second), "{first}, {second}: {asked:#?}");
    }
}

/// What the model reads as the result of the call that says `call`.
fn result(asked: &Asked, call: &str) -> String {
    let result = asked.result_of(call);
    result.map(|line| line.text.clone()).unwrap_or_default()
}

/// Request 2 is open, and `older` runs on in the background.
fn background(kit: Kit) -> Run {
    let mut run = kit.start();
    run.say("begin-read");
    run.reply("own", grep("older"));
    run.say("continue-now");
    assert_eq!(requests(&run), 2);
    let asked = run.last_asked("own");
    assert!(result(&asked, "older").contains(RECEIPT));
    in_order(&asked, &["begin-read", "continue-now"]);
    assert_eq!(run.started("grep").len(), 1);
    assert_eq!(run.cancelled("grep"), 0);
    run
}

/// Beside it, `newer` runs for the reply to request 2.
fn two_reads(kit: Kit) -> Run {
    let mut run = background(kit);
    run.reply("own", grep("newer"));
    assert_eq!(run.started("grep").len(), 2);
    assert_eq!(requests(&run), 2);
    run
}

#[test]
fn e_an_ordinary_background_completion() {
    let mut run = background(Kit::new("delivery-e-idle"));
    run.reply("own", Reply::says("reading on"));
    assert!(!run.busy());
    run.finish_about("grep", "older", Ok("old-hit"));
    assert_eq!(requests(&run), 3);
    assert_eq!(run.last_asked("own").count("old-hit"), 1);
    run.reply("own", Reply::says("read"));
    assert_eq!(run.turns(), ["answered", "answered"]);
    assert_eq!((run.busy(), requests(&run)), (false, 3));
    drop(run);

    let mut run = two_reads(Kit::new("delivery-e-two"));
    run.finish_about("grep", "older", Ok("old-hit"));
    assert_eq!((requests(&run), run.cancelled("grep")), (2, 0));
    run.finish_about("grep", "newer", Ok("new-hit"));
    assert_eq!(requests(&run), 3);
    let asked = run.last_asked("own");
    assert_eq!(result(&asked, "newer"), "new-hit");
    in_order(&asked, &["new-hit", "old-hit"]);
    run.reply("own", Reply::says("read"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!((run.busy(), requests(&run)), (false, 3));
}

#[test]
fn f_a_plugin_makes_a_report_urgent() {
    let mut run = two_reads(Kit::new("delivery-f").setup(hurries));
    run.finish_about("grep", "older", Ok("urgent-hit"));
    assert_eq!(requests(&run), 3);
    let asked = run.last_asked("own");
    assert!(result(&asked, "newer").contains(RECEIPT));
    assert_eq!(asked.count("urgent-hit"), 1);
    let last = asked.messages.last().map(|line| line.text.as_str());
    assert!(last.is_some_and(|text| text.contains("urgent-hit")));
    assert_eq!(run.cancelled("grep"), 0);
    run.reply("own", Reply::says("seen"));
    run.finish_about("grep", "newer", Ok("eventual-hit"));
    assert_eq!(requests(&run), 4);
    in_order(&run.last_asked("own"), &["urgent-hit", "eventual-hit"]);
}

#[test]
fn g_stop_outstanding_background_work() {
    let mut run = background(Kit::new("delivery-g"));
    run.reply("own", Reply::says("reading on"));
    run.stop();
    assert_eq!(run.cancelled("grep"), 1);
    assert_eq!((run.busy(), requests(&run)), (false, 2));
    run.say("check-G");
    assert_eq!(requests(&run), 3);
    let report = "was stopped before it finished";
    in_order(&run.last_asked("own"), &[report, "check-G"]);
    run.reply("own", Reply::says("checked"));
    assert_eq!((run.waiting("own"), requests(&run)), (0, 3));
}

#[test]
fn i_a_crash_while_a_completed_report_waits() {
    let mut run = two_reads(Kit::new("delivery-i").setup(carries_on));
    run.finish_about("grep", "older", Ok("saved-hit"));
    assert_eq!(requests(&run), 2);
    run.kill();
    run.restart();
    let started = run.started("grep");
    let of = |query: &str| started.iter().filter(|it| it.0.contains(query)).count();
    assert_eq!((of("older"), of("newer")), (1, 2));
    assert_eq!(requests(&run), 2);
    run.finish_about("grep", "newer", Ok("resumed-hit"));
    assert_eq!(requests(&run), 3);
    let asked = run.last_asked("own");
    assert_eq!(result(&asked, "newer"), "resumed-hit");
    in_order(&asked, &["resumed-hit", "saved-hit"]);
    run.reply("own", Reply::says("read"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!((run.busy(), requests(&run)), (false, 3));
}

/// The session in `delivery/before`, written by the kernel before it had
/// `after_calls`, killed with a request open and three messages waiting.
#[test]
fn j_open_a_session_saved_before_the_change() {
    let kit = Kit::new("delivery-j").setup(carries_on);
    let saved = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kit/delivery/before");
    let logs = kit.setup.home.session(&kit.setup.session);
    let logs = logs.path().join("logs");
    assert!(std::fs::create_dir_all(&logs).is_ok());
    let files = std::fs::read_dir(saved.join("logs")).into_iter().flatten();
    let copied = files.flatten().filter(|file| {
        let copy = std::fs::copy(file.path(), logs.join(file.file_name()));
        copy.is_ok()
    });
    assert!(copied.count() > 0, "the saved session is missing");

    let mut run = kit.start();
    assert_eq!(requests(&run), 1);
    let asked = run.last_asked("own");
    assert_eq!(asked.count("legacy-start"), 1);
    for later in ["legacy-later", "legacy-info", "legacy-now"] {
        assert!(!asked.has(later), "{later}");
    }
    run.reply("own", grep("legacy-read"));
    assert_eq!(requests(&run), 2);
    let asked = run.last_asked("own");
    assert!(result(&asked, "legacy-read").contains(RECEIPT));
    in_order(&asked, &[RECEIPT, "legacy-info", "legacy-now"]);
    assert!(!asked.has("legacy-later"));
    run.reply("own", Reply::says("legacy-answer"));
    assert_eq!(requests(&run), 3);
    in_order(&run.last_asked("own"), &["legacy-answer", "legacy-later"]);
    assert_eq!((run.input(), run.told("legacy")), (String::new(), 0));
    run.stop();
}
