//! When a message reaches the model: the acceptance scenarios A to J of
//! delivery, played as written. A plugin of the test's own sends what the
//! kit has no act for, so this names kernel types.

use std::path::Path;

use rig_harness::prelude::*;

use super::{Asked, Kit, Reply, Run, count, json};

/// The plugin's commands: the mode under test, and `Inform`.
const MODES: [(&str, DeliveryMode); 2] = [
    ("next", DeliveryMode::AfterCalls),
    ("inform", DeliveryMode::Inform),
];

const RECEIPT: &str = "Not finished yet";

/// Commands that send their text as the plugin `fixture`, each in its mode.
fn sends(app: &mut App) {
    for (command, mode) in MODES {
        let send = move |In(args): In<CommandArgs>, mut commands: Commands| {
            let message = Deliver::new(args.agent, args.args, mode);
            commands.trigger(message.with_author(Author::plugin("fixture")));
        };
        app.add_command(command, "Sends a text as the plugin.", send);
    }
}

/// Sends the user's own message `text` in the mode under test.
fn users_next(text: &'static str) -> impl Fn(&mut App) {
    move |app| {
        let change = move |mut messages: Query<&mut Incoming, Added<Admitted>>| {
            for mut message in &mut messages {
                if message.author == Author::user() && message.text() == text {
                    message.mode = DeliveryMode::AfterCalls;
                }
            }
        };
        app.add_systems(AgentPass, change.in_set(PrepareSystems::Input));
    }
}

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
fn a_start_from_idle() {
    let mut run = Kit::new("delivery-a").setup(sends).start();
    run.say("/inform context-A");
    assert_eq!((requests(&run), run.busy()), (0, false));
    run.say("/next wake-A");
    assert_eq!(requests(&run), 1);
    in_order(&run.last_asked("own"), &["context-A", "wake-A"]);
    let conversation = run.conversation();
    let writers = conversation.iter().map(|line| line.who.as_str());
    assert_eq!(writers.collect::<Vec<_>>(), ["plugin fixture"; 2]);
    run.reply("own", Reply::says("awake"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!((run.waiting("own"), requests(&run)), (0, 1));
}

#[test]
fn b_keep_both_calls_in_the_reply() {
    let kit = Kit::new("delivery-b").setup(sends);
    let mut run = kit.setup(users_next("update-B")).start();
    run.say("search");
    let right = json!({ "query": "right" });
    run.reply("own", grep("left").call("grep", right));
    assert_eq!(run.started("grep").len(), 2);
    let acts: [fn(&mut Run); 3] = [
        |run| run.say("update-B"),
        |run| run.say("/next extra-B"),
        |run| run.finish_about("grep", "right", Ok("right-hit")),
    ];
    for act in acts {
        act(&mut run);
        assert_eq!((requests(&run), run.cancelled("grep")), (1, 0));
        assert_eq!(count(&run.conversation(), RECEIPT), 0);
    }
    run.finish_about("grep", "left", Ok("left-hit"));
    assert_eq!(requests(&run), 2);
    let asked = run.last_asked("own");
    assert_eq!(result(&asked, "left"), "left-hit");
    assert_eq!(result(&asked, "right"), "right-hit");
    in_order(&asked, &["left-hit", "right-hit", "update-B", "extra-B"]);
    assert_eq!(asked.count(RECEIPT), 0);
    run.reply("own", Reply::says("found"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!((run.busy(), requests(&run)), (false, 2));
}

#[test]
fn c_order_across_modes() {
    let mut run = Kit::new("delivery-c").setup(sends).start();
    run.say("begin");
    run.queue("later-C1");
    run.say("/inform note-C1");
    run.say("/next next-C1");
    run.say("steer-C");
    run.say("/next next-C2");
    run.queue("later-C2");
    run.say("/inform note-C2");
    assert_eq!(requests(&run), 1);
    run.reply("own", Reply::says("first-C"));
    assert_eq!(requests(&run), 2);
    let now = [
        "first-C", "note-C1", "next-C1", "steer-C", "next-C2", "note-C2",
    ];
    let asked = run.last_asked("own");
    in_order(&asked, &now);
    assert!(!asked.has("later-C"));
    run.reply("own", Reply::says("second-C"));
    assert_eq!(requests(&run), 3);
    let asked = run.last_asked("own");
    in_order(&asked, &["note-C2", "second-C", "later-C1", "later-C2"]);
    run.reply("own", Reply::says("third-C"));
    assert_eq!(run.turns(), ["answered"]);
    assert_eq!((run.busy(), requests(&run)), (false, 3));
}

#[test]
fn d_a_text_answer_with_no_steer() {
    for queued in [false, true] {
        let name = format!("delivery-d-{queued}");
        let mut run = Kit::new(&name).setup(sends).start();
        run.say("begin-D");
        if queued {
            run.queue("later-D");
        }
        run.say("/next news-D");
        run.reply("own", Reply::says("first-D"));
        assert_eq!((run.turns().len(), requests(&run)), (0, 2));
        let asked = run.last_asked("own");
        in_order(&asked, &["begin-D", "first-D", "news-D"]);
        assert!(!asked.has("later-D"));
        run.reply("own", Reply::says("second-D"));
        if queued {
            assert_eq!(requests(&run), 3);
            let asked = run.last_asked("own");
            in_order(&asked, &["news-D", "second-D", "later-D"]);
            run.reply("own", Reply::says("third-D"));
        }
        assert_eq!(run.turns(), ["answered"]);
        let all = if queued { 3 } else { 2 };
        assert_eq!((run.busy(), requests(&run)), (false, all));
    }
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
fn h_quit_with_messages_awaiting_delivery() {
    let kit = Kit::new("delivery-h").setup(sends);
    let mut run = kit.setup(users_next("draft-H")).start();
    run.say("begin-H");
    run.say("draft-H");
    run.say("/next saved-H");
    assert_eq!(requests(&run), 1);
    assert!(run.quit().success);
    run.restart();
    assert_eq!((run.busy(), requests(&run)), (false, 1));
    assert_eq!(run.input(), "draft-H");
    let saved = |run: &mut Run| {
        let conversation = run.conversation();
        let saved = conversation.iter().filter(|it| it.text.contains("saved-H"));
        let writers: Vec<_> = saved.map(|line| line.who.clone()).collect();
        assert_eq!(writers, ["plugin fixture"]);
        assert_eq!(count(&conversation, "draft-H"), 0);
    };
    saved(&mut run);
    run.say("resume-H");
    assert_eq!(requests(&run), 2);
    let asked = run.last_asked("own");
    in_order(&asked, &["saved-H", "resume-H"]);
    assert!(!asked.has("draft-H"));
    run.reply("own", Reply::says("resumed"));
    assert!(run.quit().success);
    run.restart();
    assert_eq!((run.busy(), requests(&run)), (false, 2));
    assert_eq!(run.input(), "");
    saved(&mut run);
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
