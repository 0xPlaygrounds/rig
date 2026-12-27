//! The kit does what the builders lean on it for, with no plugin but its
//! own companions.

use rig_harness::prelude::*;

use rig_tools::{Shell, ShellArgs};

use super::{Companion, Ended, Kit, MAIN, Reply, Run, State, Until, What, count, json};

fn shell(command: &str) -> Reply {
    Reply::calls("shell", json!({ "command": command }))
}

#[test]
fn a_reply_streams_and_a_stop_gives_the_request_up() {
    let mut run = Kit::new("kit-stream").start();
    run.say("a plan?");
    let asked = run.last_asked("own");
    assert_eq!((asked.agent.as_str(), asked.count("a plan?")), (MAIN, 1));
    assert_eq!(asked.tools, ["edit", "grep", "read", "shell", "write"]);
    run.stream("own", "The plan ");
    run.stream("own", "is");
    assert_eq!(run.streaming(), "The plan is");
    assert!(run.sees("The plan is") && run.busy());
    run.stop();
    assert!(!run.busy());
    assert_eq!(run.waiting("own"), 0);
    run.reply_late("own", Reply::says("too late"));
    assert!(!run.sees("too late"));
    run.say("go on");
    run.reply("own", Reply::says("done").tokens(7, 3));
    assert_eq!(run.used().get("own"), Some(&(7, 3)));
    assert_eq!(run.turns().last().map(String::as_str), Some("answered"));
}

#[test]
fn a_reply_ends_in_every_way() {
    let mut run = Kit::new("kit-ends").start();
    for (reply, how) in [
        (Reply::refused("no such model"), "failed"),
        (Reply::too_long(), "failed"),
        (Reply::says("short").cut(), "answered"),
        (Reply::says("plain").without_reason(), "answered"),
    ] {
        run.say("hello");
        run.reply("own", reply);
        let last = run.turns().pop().unwrap_or_default();
        assert!(last.starts_with(how), "{last}");
    }
    // A failed turn gives the text back.
    run.say("once more");
    run.reply("own", Reply::overloaded());
    assert_eq!(run.waiting("own"), 0);
    run.wait(3);
    assert_eq!(run.waiting("own"), 1);
    run.reply("own", Reply::refused("out of credit"));
    assert_eq!(run.input(), "once more");
    // A call cut in its middle.
    run.say("write it");
    let cut = Reply::says("ok").cut_in_call("write", "{\"path\":\"b.txt\",\"con");
    run.reply("own", cut);
    assert_eq!(run.file("b.txt"), None);
}

#[test]
fn tools_end_when_the_test_says_and_files_are_real() {
    let mut run = Kit::new("kit-tools").file("a.txt", "one").start();
    let write = json!({ "path": "b.txt", "content": "two" });
    let reply = Reply::calls("read", json!({ "path": "a.txt" })).call("write", write);
    let query = json!({ "query": "x" });
    run.will("own", [reply.call("grep", query)]);
    run.say("go");
    assert_eq!(run.file("b.txt").as_deref(), Some("two"));
    assert_eq!(run.asked("own").len(), 1);
    run.finish("grep", "nothing");
    let asked = run.last_asked("own");
    let read = asked
        .result_of("a.txt")
        .map(|line| line.text.contains("one"));
    assert_eq!(read, Some(true));
    assert_eq!(
        asked.result_of("grep").map(|it| it.text.as_str()),
        Some("nothing")
    );
    run.reply("own", shell("rm a.txt"));
    assert!(run.file("a.txt").is_some());
    run.finish("shell", "");
    assert_eq!(run.file("a.txt"), None);
    run.reply("own", shell("make"));
    run.fail_call("shell", "no rule");
    let failed = run.last_asked("own").result_of("make").cloned();
    assert_eq!(failed.map(|line| line.who), Some("failed".to_owned()));
    run.reply("own", shell("sleep"));
    run.stop();
    assert_eq!(run.cancelled("shell"), 1);
    assert_eq!(run.started("shell").len(), 3);
}

#[test]
fn a_question_is_answered_closed_and_stopped() {
    let kit = Kit::new("kit-asks").file("x", "").file("y", "");
    let kit = kit.at_once("shell", |_| "ok".to_owned());
    let mut run = kit.with(Companion::asks("careful", "shell", "rm")).start();
    run.will("own", [shell("ls"), shell("rm x"), shell("rm y")]);
    run.say("clean up");
    assert_eq!(run.started("shell").len(), 1);
    assert_eq!(run.question().title, "Run rm x?");
    run.choose("Yes");
    assert_eq!(run.file("x"), None);
    assert_eq!(run.question().title, "Run rm y?");
    run.close_question();
    assert!(run.last_asked("own").has("said no"));
    run.reply("own", shell("rm y"));
    run.stop();
    assert!(run.questions().is_empty());
    run.confirm_late();
    assert!(run.file("y").is_some());
}

#[test]
fn a_command_tells_and_lists() {
    let mut run = Kit::new("kit-commands")
        .with(Companion::says("other", "context", "theirs"))
        .with(Companion::lists(
            "git",
            "branch",
            "Branch",
            &["main", "dev"],
        ))
        .start();
    run.say("/context");
    assert_eq!(run.told("theirs"), 1);
    run.say("/branch");
    assert_eq!(run.question().choices.len(), 2);
    run.choose("dev");
    assert_eq!(run.told("chosen: dev"), 1);
    run.say("/nothing");
    assert_eq!(run.input(), "/nothing");
    assert!(run.asked("own").is_empty() && run.conversation().is_empty());
}

#[test]
fn companions_hold_refuse_and_edit() {
    let mut run = Kit::new("kit-companions")
        .with(Companion::holds("slow", What::Requests, Until::Millis(300)))
        .with(Companion::holds(
            "slower",
            What::Requests,
            Until::Millis(500),
        ))
        .with(Companion::refuses("strict", "shell", "push").only_for("P"))
        .with(Companion::adds_section("house", "House rules", "Be brief."))
        .with(Companion::drops_tool("trim", "grep"))
        .start();
    run.say("hi");
    run.wait_ms(400);
    assert!(run.asked("own").is_empty());
    run.wait_ms(100);
    let asked = run.last_asked("own");
    let rules = asked.system.iter().find(|it| it.name == "House rules");
    assert_eq!(rules.map(|it| it.text.as_str()), Some("Be brief."));
    assert!(!asked.tools.contains(&"grep".to_owned()));
    run.reply("own", shell("git push"));
    assert_eq!(run.started("shell").len(), 1);
    run.add_agent("P");
    run.say_to("P", "you too");
    run.wait(1);
    run.reply_about("own", "you too", shell("git push"));
    run.wait(1);
    let refused = run.asked("own").into_iter().rfind(|it| it.agent == "P");
    assert!(refused.is_some_and(|it| it.has("strict refuses it")));
    assert_eq!(run.started("shell").len(), 1);
}

#[test]
fn a_hold_ends_with_the_turn_or_lets_some_pass() {
    let mut run = Kit::new("kit-holds")
        .with(Companion::holds("gate", What::Requests, Until::Never).after(1))
        .with(Companion::holds("lock", What::Calls("shell"), Until::Never))
        .start();
    run.will("own", [Reply::says("one")]);
    run.say("first");
    assert_eq!(run.turns(), ["answered"]);
    run.say("second");
    run.wait(60);
    assert_eq!(run.asked("own").len(), 1);
    run.stop();
    assert!(!run.busy());
}

#[test]
fn someone_outside_is_asked_and_answers() {
    let kit = Kit::new("kit-outside");
    let tracker = kit.outside("tracker");
    let ask = move |app: &mut App| {
        let tracker = tracker.clone();
        let look = move |In(args): In<CommandArgs>, wake: Res<Wake>, mut commands: Commands| {
            let pool = bevy_tasks::IoTaskPool::get();
            let answer = tracker.clone().ask(args.args);
            commands.spawn(Running::spawn(pool, &wake, answer));
        };
        let told = |done: On<Insert<Done<Result<String, String>>>>,
                    answers: Query<&Done<Result<String, String>>>,
                    mut notices: MessageWriter<Notice>| {
            if let Ok(Done(answer)) = answers.get(done.entity) {
                notices.write(Notice::info(None, format!("{answer:?}")));
            }
        };
        app.add_command("look", "Looks an issue up.", look)
            .add_observer(told);
    };
    let mut run = kit.setup(ask).start();
    run.say("/look 1");
    run.say("/look 2");
    run.finish_about("tracker", "2", Err("not found"));
    run.finish("tracker", "a bug");
    assert_eq!(run.told("Err(\"not found\")"), 1);
    assert_eq!(run.told("Ok(\"a bug\")"), 1);
}

#[test]
fn ticks_and_a_note_answer_a_question_of_several() {
    let ask = |app: &mut App| {
        let open = |In(args): In<NoArgs>, mut commands: Commands| {
            let ask = ["a", "b", "c"].iter().fold(Ask::new("Which?"), |ask, id| {
                ask.with(Choice::new(*id, format!("file {id}")).checked())
            });
            let ask = ask.multiple().free_text();
            commands.spawn((ask, ForAgent(args.agent)));
        };
        let told = |answered: On<Add<Outcome>>,
                    asks: Query<&Outcome, With<Ask>>,
                    mut notices: MessageWriter<Notice>| {
            if let Some(answer) = asks.get(answered.entity).ok().and_then(Answer::of) {
                let note = answer.text.unwrap_or_default();
                let said = format!("{} ({note})", answer.choices.join("+"));
                notices.write(Notice::info(None, said));
            }
        };
        app.add_command("which", "Asks.", open).add_observer(told);
    };
    let mut run = Kit::new("kit-ticks").setup(ask).start();
    run.say("/which");
    assert!(run.question().choices.iter().all(|choice| choice.ticked));
    run.tick("file b", false);
    assert!(run.question().says("[ ] file b"));
    run.confirm("keep it");
    assert_eq!(run.told("a+c (keep it)"), 1);
    run.say("/which");
    run.tick("file a", false);
    run.tick("file a", true);
    run.confirm("");
    assert_eq!(run.told("a+b+c ()"), 1);
}

#[test]
fn results_ends_and_reports_are_held_too() {
    let report = |app: &mut App| {
        let send = |In(args): In<NoArgs>, mut commands: Commands| {
            let report = Deliver::new(args.agent, "found it", DeliveryMode::Inform);
            commands.trigger(report.with_author(Author::plugin("scout")));
        };
        app.add_command("report", "Reports.", send);
    };
    let checks = Companion::holds("checks", What::Results("shell"), Until::Millis(500));
    let lingers = Companion::holds("lingers", What::Ends, Until::Millis(500));
    let keeps = Companion::holds("keeps", What::Reports, Until::Stopped);
    let kit = Kit::new("kit-more-holds").setup(report);
    let kit = kit.with(checks).with(lingers).with(keeps.only_for(MAIN));
    let mut run = kit.start();
    run.say("go");
    run.reply("own", shell("ls"));
    run.finish("shell", "a b");
    assert_eq!(run.waiting("own"), 0);
    run.wait_until(2, "the result is let go", |run| run.waiting("own") == 1);
    run.reply("own", Reply::says("done"));
    assert!(run.busy());
    run.wait(1);
    assert_eq!(run.turns(), ["answered"]);
    run.say("/report");
    run.wait(60);
    assert_eq!(count(&run.conversation(), "found it"), 0);
    run.stop();
    assert_eq!(count(&run.conversation(), "found it"), 1);
    assert_eq!(run.asked("own").len(), 2);
}

#[test]
fn the_kernels_stamps_age_with_the_clock() {
    let ages = |app: &mut App| {
        let tell = |In(_): In<NoArgs>,
                    calls: Query<&Started, (With<ToolRequest>, Without<Outcome>)>,
                    waits: Query<&Backoff>,
                    alarms: Query<Has<Due>, With<WakeAt>>,
                    mut notices: MessageWriter<Notice>| {
            for started in &calls {
                let ran = started.at.elapsed().unwrap_or_default().as_secs();
                notices.write(Notice::info(None, format!("runs for {ran} s")));
            }
            for due in &alarms {
                let rings = if due { "rang" } else { "is set" };
                notices.write(Notice::info(None, format!("the alarm {rings}")));
            }
            for wait in &waits {
                let left = wait.seconds_left();
                notices.write(Notice::info(None, format!("again in {left} s")));
            }
        };
        // What the clock alone must not set off.
        let changed = |starts: Query<(), (Changed<Started>, With<ToolRequest>)>,
                       mut notices: MessageWriter<Notice>| {
            for () in &starts {
                notices.write(Notice::info(None, "a start changed"));
            }
        };
        app.add_command("ages", "Tells how old things are.", tell)
            .add_systems(PostUpdate, changed);
        let alarm = WakeAt::after(Duration::from_secs(31));
        app.world_mut().spawn(alarm);
    };
    // The machine's clock goes on by itself, more so under load.
    let lose_time = || std::thread::sleep(Duration::from_millis(1100));
    let kit = Kit::new("kit-ages").setup(ages).reminds_after(600);
    let mut run = kit.start();
    run.say("go");
    run.reply("own", shell("make"));
    run.wait(30);
    lose_time();
    run.say("/ages");
    assert_eq!(run.told("runs for 30 s"), 1);
    assert_eq!(run.told("the alarm is set"), 1);
    assert_eq!(run.told("a start changed"), 1);
    assert_eq!(run.asked("own").len(), 1);
    run.finish("shell", "made");
    // A first retry waits for two seconds, or up to a quarter less.
    run.reply("own", Reply::overloaded());
    lose_time();
    run.say("/ages");
    assert_eq!(run.told("again in 2 s"), 1);
    run.wait(1);
    lose_time();
    run.say("/ages");
    assert_eq!(run.told("the alarm rang"), 1);
    assert_eq!(run.told("again in 1 s"), 1);
}

/// Runs, after each `shell` call, a real command that says it started, then
/// waits for a file that never comes.
fn formatter(app: &mut App) {
    #[derive(Component)]
    struct Formatted;
    let format = |calls: Query<Entity, (ReadyToSettle, ToolCalls, Without<Formatted>)>,
                  (processes, root): (Res<Processes>, Res<ProjectRoot>),
                  wake: Res<Wake>,
                  mut commands: Commands| {
        for call in &calls {
            let shell = Shell {
                launcher: processes.launcher().in_dir(&root.0),
                ..Shell::default()
            };
            let line = "echo > started; while [ ! -e never ]; do sleep 0.05; done";
            let work = async move { shell.run(ShellArgs::new(line)).await.is_ok() };
            let running = Running::spawn(bevy_tasks::IoTaskPool::get(), &wake, work);
            commands.entity(call).insert(Formatted);
            commands.spawn((Name::new("formatting"), HoldOf(call), running));
        }
    };
    app.add_systems(AgentPass, format.in_set(ReviewSystems::Act));
}

/// A run whose formatter is in the middle.
fn formatting(name: &str) -> Run {
    let kit = Kit::new(name).setup(formatter);
    let mut run = kit.at_once("shell", |_| "ok".to_owned()).start();
    run.say("go");
    run.act_until(
        "the formatter runs",
        // The script may write before its process is listed.
        |run| run.file("started").is_some() && !run.processes().is_empty(),
        |run| run.reply("own", shell("ls")),
    );
    assert_eq!(run.processes().len(), 1);
    run
}

#[test]
fn a_stop_in_the_middle_of_a_command_ends_it() {
    let mut run = formatting("kit-until-stop");
    run.stop();
    assert!(!run.busy());
    run.processes_end();
    assert_eq!(run.asked("own").len(), 1);
    run.say("go on");
    assert!(run.last_asked("own").result_of("ls").is_some());
}

#[test]
fn a_kill_in_the_middle_of_a_command_leaves_no_process() {
    let mut run = formatting("kit-until-kill");
    run.kill();
    assert!(run.processes().is_empty());
}

#[test]
#[should_panic(expected = "not yet: a file nobody writes")]
fn an_act_that_never_gets_there_fails() {
    let mut run = Kit::new("kit-until-never").start();
    run.act_until(
        "a file nobody writes",
        |run| run.file("never").is_some(),
        |run| run.say("go"),
    );
}

#[test]
fn a_killed_app_and_one_that_quit_start_again() {
    let mut run = Kit::new("kit-restart").start();
    run.will(
        "own",
        [shell("one").call("shell", json!({ "command": "two" }))],
    );
    run.say("work");
    run.finish("shell", "did one");
    run.kill();
    run.restart();
    assert_eq!(run.asked("own").len(), 1);
    let states: Vec<_> = run.started("shell").into_iter().map(|it| it.1).collect();
    assert_eq!(states, [State::Answered, State::Lost]);
    assert!(run.sees("did one"));
    run.say("and now?");
    run.reply("own", Reply::says("fine"));
    assert!(run.quit().success);
    run.restart();
    assert_eq!(count(&run.conversation(), "fine"), 1);
    let first = run.session();
    assert!(run.quit().success);
    run.new_session(|kit| kit.instructions("Always answer in French."));
    assert_ne!(run.session(), first);
    assert!(run.conversation().is_empty());
    run.say("hello");
    let asked = run.last_asked("own");
    let french = asked.system.iter().any(|it| it.text.contains("French"));
    assert!(french && asked.agent == MAIN);
}

#[test]
fn a_run_without_a_person_ends_and_a_bad_option_refuses_it() {
    let kit = Kit::new("kit-nobody").nobody_there();
    let mut run = kit.with(Companion::asks("careful", "shell", "rm")).start();
    run.will("own", [shell("rm x"), Reply::says("I could not")]);
    run.say("clean up");
    assert!(run.questions().is_empty() && run.started("shell").is_empty());
    assert!(run.quit().success);

    drop(run);
    let kit = Kit::new("kit-option").option("answers", Some("a.toml"));
    let taken = |app: &mut App| {
        app.add_flag(Flag::new("answers", "The answers.").value("FILE"));
    };
    let mut run = kit.start();
    let ended = run.ended().unwrap_or(Ended {
        success: true,
        why: String::new(),
    });
    assert!(!ended.success && ended.why.contains("answers"), "{ended:?}");
    run.quit();
    run.restart_with(|kit| kit.setup(taken));
    assert_eq!(run.ended(), None);
}

#[test]
fn the_same_run_has_the_same_transcript() {
    let story = || {
        let mut run = Kit::new("kit-same").start();
        run.will("own", [shell("ls")]);
        run.say("go");
        run.wait(20);
        run.finish("shell", "a b");
        // The reminder after 15 seconds asked once, and the result again.
        run.reply("own", Reply::says("waiting"));
        run.reply("own", Reply::says("done"));
        run.transcript()
    };
    let first = story();
    assert_eq!(first, story());
    let places = [
        "the user, to main: go",
        "sees main say: done",
        "ended, answered",
    ];
    let places = places.map(|text| first.find(text));
    assert!(places.iter().all(Option::is_some) && places.is_sorted());
}
