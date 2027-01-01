use super::*;
use crate::traces::{AGENTS, ALL, Stage, Step, play};
use std::collections::BTreeSet;

fn agent(number: usize) -> Target {
    Target::new(format!("node-{number}"), "session", "main")
}

fn voice(epoch: Option<Epoch>, event: Voice) -> Input {
    let epoch = epoch.unwrap_or(Epoch(0));
    Input::Voice { epoch, event }
}

/// Offers a sample of `reply`.
fn sound(companion: &mut Companion, epoch: Option<Epoch>, reply: u64) -> Sound {
    companion.sound(epoch.unwrap_or(Epoch(0)), reply, &[1])
}

fn call() -> Voice {
    Voice::Call {
        call: 1,
        name: "look".to_owned(),
        arguments: "{}".to_owned(),
    }
}

/// Speaks to agent 1.
fn talking() -> Companion {
    let mut companion = Companion::default();
    let _ = companion.step(Input::Pin(agent(1)));
    let _ = companion.step(Input::Talk(true));
    companion
}

/// Switches, with the devices released at once.
fn switch(companion: &mut Companion, number: usize) -> Option<Epoch> {
    let old = companion.epoch();
    let _ = companion.step(Input::Pin(agent(number)));
    if let Some(old) = old {
        let _ = companion.step(Input::Released(old));
    }
    companion.epoch()
}

fn command(effects: &[Effect]) -> Option<CommandId> {
    effects.iter().find_map(|effect| match effect {
        Effect::Submit { command, .. } | Effect::Invoke { command, .. } => Some(*command),
        _ => None,
    })
}

fn answer(command: Option<CommandId>, number: usize) -> Input {
    Input::Answered {
        command: command.unwrap_or(CommandId(0)),
        target: agent(number),
        output: "done".to_owned(),
    }
}

fn discards(effects: &[Effect]) -> bool {
    matches!(effects, [Effect::Discarded(_)])
}

/// The companion with two agents and devices that close at once.
#[derive(Default)]
struct Synthetic {
    companion: Companion,
    contexts: Vec<Epoch>,
    reached: Vec<(Target, String)>,
    told: Vec<Epoch>,
}

impl Synthetic {
    fn give(&mut self, input: Input) {
        for effect in self.companion.step(input) {
            match effect {
                Effect::Open { epoch, .. } => self.contexts.push(epoch),
                Effect::Close(epoch) => self.give(Input::Released(epoch)),
                Effect::Submit { target, text, .. } | Effect::Record { target, text } => {
                    self.reached.push((target, text));
                }
                Effect::Tell { epoch, .. } | Effect::Output { epoch, .. } => self.told.push(epoch),
                _ => {}
            }
        }
    }

    fn context(&self, number: usize) -> Option<Epoch> {
        self.contexts.get(number.checked_sub(1)?).copied()
    }
}

impl Stage for Synthetic {
    fn act(&mut self, step: Step<'_>) {
        match step {
            // Nothing of the display comes here, and an agent at work is its
            // session's business.
            Step::Display(_) | Step::Busy(_) | Step::Idle(_) => {}
            Step::Target(number) => {
                self.give(Input::Pin(agent(number)));
                self.give(Input::Talk(true));
            }
            Step::Heard { context, text } => {
                let epoch = self.context(context);
                self.give(voice(epoch, Voice::Heard(text.to_owned())));
            }
            Step::Gone(number) => self.give(Input::Gone {
                target: agent(number),
                why: "closed".to_owned(),
            }),
        }
    }

    fn reached(&mut self, number: usize) -> Vec<String> {
        let to = agent(number);
        let of = self.reached.iter().filter(|(target, _)| *target == to);
        of.map(|(_, text)| text.clone()).collect()
    }

    fn told(&mut self, context: usize) -> usize {
        let epoch = self.context(context);
        self.told
            .iter()
            .filter(|told| Some(**told) == epoch)
            .count()
    }
}

#[test]
fn every_trace_holds() {
    for (name, trace) in ALL {
        let broken = play(trace, &mut Synthetic::default());
        assert_eq!(broken, Ok(Vec::new()), "{name}");
    }
}

/// A companion with the faults the traces are there to find: it follows the
/// display, sends whatever comes to whom it speaks to now, and tells voice of
/// each look.
#[derive(Default)]
struct Faulty {
    now: usize,
    reached: Vec<(usize, String)>,
    told: usize,
}

impl Stage for Faulty {
    fn act(&mut self, step: Step<'_>) {
        match step {
            Step::Display(number) => {
                self.now = number;
                self.told += 1;
            }
            Step::Target(number) => self.now = number,
            Step::Heard { text, .. } => self.reached.push((self.now, text.to_owned())),
            Step::Gone(number) => {
                self.now = AGENTS.into_iter().find(|it| *it != number).unwrap_or(0)
            }
            Step::Busy(_) | Step::Idle(_) => {}
        }
    }

    fn reached(&mut self, number: usize) -> Vec<String> {
        let of = self.reached.iter().filter(|(to, _)| *to == number);
        of.map(|(_, text)| text.clone()).collect()
    }

    fn told(&mut self, _: usize) -> usize {
        self.told
    }
}

#[test]
fn the_traces_find_planted_faults() {
    let found = |name: &str| {
        let trace = ALL.iter().find(|(it, _)| *it == name);
        trace.map(|(_, trace)| play(trace, &mut Faulty::default()))
    };
    let broken = |lines: &[&str]| -> Option<Result<Vec<String>, traces::BadLine>> {
        Some(Ok(lines.iter().map(|it| (*it).to_owned()).collect()))
    };
    assert_eq!(
        found("display"),
        broken(&["`after` reached [2], not [1]", "voice 1 was told 1"])
    );
    assert_eq!(found("late"), broken(&["`too late` reached [2], not []"]));
    let orphan = "`orphan` reached [2], not []";
    assert_eq!(found("gone"), broken(&[orphan, orphan]));
}

#[test]
fn a_line_that_cannot_be_read_is_named() {
    for bad in ["target 3", "hears 1 x", "heard x y", "untold"] {
        let trace = format!("target 1\n{bad}");
        let played = play(&trace, &mut Synthetic::default());
        assert_eq!(played, Err(traces::BadLine(2)), "{bad}");
    }
}

/// Back at the same agent, what the first context left is as stale as it was.
#[test]
fn nothing_of_the_first_context_enters_the_third() {
    let mut companion = talking();
    let first = companion.epoch();
    let heard = Voice::Heard("go".to_owned());
    let asked = command(&companion.step(voice(first, heard.clone())));
    let called = command(&companion.step(voice(first, call())));
    assert!(asked.is_some() && called.is_some() && asked != called);
    let second = switch(&mut companion, 2);
    let third = switch(&mut companion, 1);
    assert!(first < second && second < third);

    for event in [heard, Voice::Replying(1), call(), Voice::PersonStarted] {
        assert!(discards(&companion.step(voice(first, event))));
    }
    assert!(discards(
        &companion.step(voice(first, Voice::Ended("over".to_owned())))
    ));
    assert!(discards(&companion.step(answer(asked, 1))));
    assert!(discards(&companion.step(answer(called, 1))));
    assert_eq!(companion.epoch(), third);
    // The third works, and its numbers are its own.
    let again = companion.step(voice(third, call()));
    assert!(command(&again).is_some_and(|it| Some(it) > called));
    assert_eq!(companion.step(voice(third, Voice::Replying(1))), []);
    assert_eq!(sound(&mut companion, first, 1), Sound::Stale);
    assert_eq!(sound(&mut companion, third, 1), Sound::Taken);
}

#[test]
fn a_switch_silences_first_and_opens_once_the_devices_are_free() {
    let mut companion = talking();
    let Some(first) = companion.epoch() else {
        return assert!(companion.epoch().is_some());
    };
    let closes = [Effect::Silence(first), Effect::Close(first)];
    assert_eq!(companion.step(Input::Pin(agent(2))), closes);
    // A second change of mind opens nothing that is not wanted any more.
    assert_eq!(companion.step(Input::Pin(agent(1))), []);
    assert_eq!(companion.step(Input::Talk(true)), []);
    let opened = companion.step(Input::Released(first));
    assert!(matches!(
        opened.as_slice(),
        [Effect::Open { epoch, target }] if *epoch > first && *target == agent(1)
    ));
    assert_eq!(companion.step(Input::Released(first)), []);
}

#[test]
fn last_words_are_a_request_unless_the_person_left() {
    let words = || Voice::Heard("last words".to_owned());
    let mut companion = talking();
    let first = companion.epoch();
    let _ = companion.step(Input::Talk(false));
    let sent = companion.step(voice(first, words()));
    assert!(matches!(
        sent.as_slice(),
        [Effect::Submit { target, .. }] if *target == agent(1)
    ));
    let _ = companion.step(Input::Pin(agent(2)));
    let kept = companion.step(voice(first, words()));
    assert!(matches!(
        kept.as_slice(),
        [Effect::Record { target, .. }] if *target == agent(1)
    ));
    let _ = companion.step(Input::Gone {
        target: agent(1),
        why: "closed".to_owned(),
    });
    assert!(discards(&companion.step(voice(first, words()))));
}

/// Trailing words start work only if the person closed the microphone, and
/// nothing went wrong since.
#[test]
fn words_after_a_failure_start_no_work() {
    let words = || Voice::Heard("do it".to_owned());
    let records = |effects: &[Effect]| matches!(effects, [Effect::Record { .. }]);
    let mut companion = talking();
    let epoch = companion.epoch();
    let _ = companion.step(voice(epoch, Voice::Ended("failure".to_owned())));
    assert!(records(&companion.step(voice(epoch, words()))));

    let mut companion = talking();
    let epoch = companion.epoch();
    let _ = companion.step(Input::Talk(false));
    let _ = companion.step(Input::Gone {
        target: agent(1),
        why: "lost".to_owned(),
    });
    assert!(discards(&companion.step(voice(epoch, words()))));
    let _ = companion.step(Input::Back(agent(1)));
    assert!(records(&companion.step(voice(epoch, words()))));
}

#[test]
fn an_interrupted_reply_stays_silent_and_its_calls_are_answered() {
    let mut companion = talking();
    let epoch = companion.epoch();
    let begins = |reply| voice(epoch, Voice::Replying(reply));
    assert_eq!(companion.step(begins(3)), []);
    assert_eq!(sound(&mut companion, epoch, 3), Sound::Taken);
    let called = command(&companion.step(voice(epoch, call())));
    for interruption in [voice(epoch, Voice::PersonStarted), Input::Hush] {
        let quiet = companion.step(interruption);
        assert!(matches!(quiet.as_slice(), [Effect::Silence(_)]));
        assert_eq!(sound(&mut companion, epoch, 3), Sound::Stale);
    }
    // The tool ran, and a model not told so would run it again.
    assert!(matches!(
        companion.step(answer(called, 1)).as_slice(),
        [Effect::Output { call: 1, .. }]
    ));
    assert!(discards(&companion.step(answer(called, 1))));
    // Nor does one sound that was cut off before it was heard.
    assert_eq!(companion.step(begins(4)), []);
    let _ = companion.step(Input::Hush);
    assert_eq!(sound(&mut companion, epoch, 4), Sound::Stale);
    assert_eq!(companion.step(begins(5)), []);
    assert_eq!(sound(&mut companion, epoch, 5), Sound::Taken);
}

#[test]
fn a_misrouted_answer_is_not_the_answer() {
    let mut companion = talking();
    let epoch = companion.epoch();
    let asked = command(&companion.step(voice(epoch, call())));
    assert!(discards(&companion.step(answer(asked, 2))));
    assert!(matches!(
        companion.step(answer(asked, 1)).as_slice(),
        [Effect::Output { .. }]
    ));
}

#[test]
fn a_lost_target_is_shown_and_never_replaced_or_reopened() {
    let mut companion = talking();
    let first = companion.epoch();
    let why = "node-1 cannot be reached".to_owned();
    let lost = companion.step(Input::Gone {
        target: agent(1),
        why: why.clone(),
    });
    assert!(matches!(
        lost.as_slice(),
        [Effect::Silence(_), Effect::Close(_), Effect::Show(shown)] if *shown == why
    ));
    if let Some(first) = first {
        assert_eq!(companion.step(Input::Released(first)), []);
    }
    assert_eq!(companion.target(), Some(&agent(1)));
    assert_eq!(companion.step(Input::Talk(true)), [Effect::Show(why)]);
    assert_eq!(companion.step(Input::Back(agent(1))), []);
    assert_eq!(companion.epoch(), None);
    let opened = companion.step(Input::Talk(true));
    assert!(matches!(opened.as_slice(), [Effect::Open { .. }]));
}

#[test]
fn a_touch_ends_control_whatever_the_network_does() {
    let mut companion = Companion::default();
    let mut allow = || {
        let armed = companion.step(Input::Allow(agent(2)));
        armed.iter().find_map(|effect| match effect {
            Effect::Arm { lease, .. } => Some(*lease),
            _ => None,
        })
    };
    let (Some(old), Some(lease)) = (allow(), allow()) else {
        return assert!(allow().is_some());
    };
    let act = |lease| Input::Act {
        lease,
        act: "click".to_owned(),
    };
    assert!(discards(&companion.step(act(old))));
    let acts = companion.step(act(lease));
    assert!(matches!(acts.as_slice(), [Effect::Perform { .. }]));
    let target = agent(2);
    assert_eq!(
        companion.step(Input::Touched),
        [Effect::Disarm(lease), Effect::Revoked { lease, target }]
    );
    assert!(discards(&companion.step(act(lease))));
    assert_eq!(companion.step(Input::Touched), []);
}

#[test]
fn a_stalled_speaker_bounds_the_sound_and_a_switch_drops_it() {
    let mut companion = talking();
    let (Some(first), mut played) = (companion.epoch(), Vec::new()) else {
        return assert!(companion.epoch().is_some());
    };
    let begins = |epoch| voice(Some(epoch), Voice::Replying(1));
    assert_eq!(companion.step(begins(first)), []);
    // One piece larger than all that may wait, and a speaker that takes none.
    let piece: Vec<i16> = (0..30_000).chain(0..30_000).collect();
    let taken = SOUND_LIMIT;
    assert_eq!(companion.sound(first, 1, &piece), Sound::Full { taken });
    let rest = piece.get(taken..).unwrap_or_default();
    companion.play(|_| 0);
    assert_eq!(companion.sound(first, 1, rest), Sound::Full { taken: 0 });
    // It takes some, and the rest goes in behind what waits.
    companion.play(|samples| {
        let some = samples.len().min(20_000);
        played.extend_from_slice(samples.get(..some).unwrap_or_default());
        some
    });
    assert_eq!(companion.sound(first, 1, rest), Sound::Taken);
    companion.play(|samples| {
        played.extend_from_slice(samples);
        samples.len()
    });
    assert!(played == piece, "each sample once, in order");

    // Stalled and full, a switch is not held up, and the producer that was
    // told to wait comes too late.
    assert_eq!(companion.sound(first, 1, &piece), Sound::Full { taken });
    let closes = [Effect::Silence(first), Effect::Close(first)];
    assert_eq!(companion.step(Input::Pin(agent(2))), closes);
    assert_eq!(companion.sound(first, 1, rest), Sound::Stale);
    let _ = companion.step(Input::Released(first));
    let Some(second) = companion.epoch() else {
        return assert!(companion.epoch().is_some());
    };
    assert_eq!(companion.step(begins(second)), []);
    assert_eq!(companion.sound(first, 1, rest), Sound::Stale);
    assert_eq!(companion.sound(second, 1, &[7]), Sound::Taken);
    played.clear();
    companion.play(|samples| {
        played.extend_from_slice(samples);
        samples.len()
    });
    assert_eq!(played, [7]);

    // An interruption drops what waits as well.
    assert_eq!(companion.sound(second, 1, &piece), Sound::Full { taken });
    assert_eq!(companion.step(Input::Hush), [Effect::Silence(second)]);
    companion.play(|samples| {
        played.extend_from_slice(samples);
        samples.len()
    });
    assert_eq!(played, [7]);
}

/// What holds of any order of events, stale ones among them.
#[derive(Default)]
struct Ledger {
    target: Option<Target>,
    gone: BTreeSet<usize>,
    live: Option<Epoch>,
    /// Contexts whose devices are not released.
    open: BTreeSet<Epoch>,
    owners: BTreeMap<Epoch, Target>,
    lease: Option<Lease>,
    /// The context each command was asked in, and the command now answered.
    asked: BTreeMap<CommandId, Epoch>,
    answering: Option<CommandId>,
    /// The person closed the microphone, and nothing else happened to it.
    finished: bool,
}

impl Ledger {
    fn judge(&mut self, effect: &Effect) -> Result<(), &'static str> {
        let gone = |target: &Target| self.gone.iter().any(|it| agent(*it) == *target);
        let ok = match effect {
            Effect::Open { epoch, target } => {
                let ok = self.open.is_empty()
                    && self.target.as_ref() == Some(target)
                    && !gone(target)
                    && !self.owners.contains_key(epoch);
                self.open.insert(*epoch);
                self.owners.insert(*epoch, target.clone());
                self.live = Some(*epoch);
                ok
            }
            Effect::Close(epoch) => self.live.take() == Some(*epoch),
            Effect::Silence(epoch) => self.live == Some(*epoch),
            Effect::Tell { epoch, .. } | Effect::Output { epoch, .. } => {
                let asked = self.answering.and_then(|it| self.asked.remove(&it));
                self.live == Some(*epoch) && asked == Some(*epoch)
            }
            // The words name the context they were said in.
            Effect::Submit { target, text, .. } | Effect::Record { target, text } => {
                let submit = matches!(effect, Effect::Submit { .. });
                let works = self.live.is_some() || self.finished;
                let said = self
                    .owners
                    .iter()
                    .find(|(epoch, _)| format!("{epoch:?}") == *text);
                said.is_some_and(|(_, owner)| owner == target) && !gone(target) && submit == works
            }
            Effect::Invoke { target, .. } => self.target.as_ref() == Some(target) && !gone(target),
            Effect::Arm { lease, target } => {
                let ok = self.lease.is_none() && !gone(target);
                self.lease = Some(*lease);
                ok
            }
            Effect::Perform { lease, .. } => self.lease == Some(*lease),
            Effect::Disarm(lease) => self.lease.take() == Some(*lease),
            Effect::Revoked { .. } | Effect::Show(_) | Effect::Discarded(_) => true,
        };
        ok.then_some(()).ok_or("the effect breaks a rule")
    }
}

/// A number below `end` from a fixed sequence.
fn draw(seed: &mut u64, end: u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) % end
}

#[test]
fn the_rules_hold_in_any_order_of_events() {
    let (mut opened, mut late, mut played_samples) = (0, 0, 0);
    for run in 0..2_000_u64 {
        let mut seed = run;
        let (mut companion, mut ledger) = (Companion::default(), Ledger::default());
        let mut played = Vec::new();
        for _ in 0..60 {
            let number = if draw(&mut seed, 2) == 0 { 1 } else { 2 };
            let epoch = Epoch(draw(&mut seed, companion.epochs + 1) + 1);
            let input = match draw(&mut seed, 16) {
                0 | 1 => Input::Pin(agent(number)),
                2 | 3 => Input::Talk(draw(&mut seed, 4) > 0),
                4 | 5 => Input::Released(epoch),
                6 => voice(Some(epoch), Voice::Heard(format!("{epoch:?}"))),
                // A sample names its context. All that plays is of the open one.
                7 => {
                    let sample = i16::try_from(epoch.0).unwrap_or(0);
                    let offered = companion.sound(epoch, draw(&mut seed, 2), &[sample]);
                    assert!(offered == Sound::Stale || ledger.live == Some(epoch));
                    if draw(&mut seed, 2) == 0 {
                        companion.play(|samples| {
                            let of = |it: &i16| u64::try_from(*it).ok().map(Epoch);
                            assert!(samples.iter().all(|it| of(it) == ledger.live));
                            played_samples += samples.len();
                            samples.len()
                        });
                    }
                    continue;
                }
                8 => voice(Some(epoch), call()),
                9 => answer(
                    Some(CommandId(draw(&mut seed, companion.commands + 1))),
                    number,
                ),
                10 if draw(&mut seed, 2) == 0 => Input::Hush,
                10 => Input::Back(agent(number)),
                11 => Input::Gone {
                    target: agent(number),
                    why: String::new(),
                },
                12 if draw(&mut seed, 2) == 0 => Input::Touched,
                12 => Input::Allow(agent(number)),
                13 => voice(Some(epoch), Voice::Replying(draw(&mut seed, 2))),
                14 => voice(Some(epoch), Voice::Ended(String::new())),
                _ => Input::Act {
                    lease: Lease(draw(&mut seed, companion.leases + 1)),
                    act: String::new(),
                },
            };
            match &input {
                // Only what was closed is released.
                Input::Released(epoch) if ledger.live == Some(*epoch) => continue,
                Input::Released(epoch) => {
                    ledger.open.remove(epoch);
                }
                Input::Pin(target) => {
                    ledger.finished &= ledger.target.as_ref() == Some(target);
                    ledger.target = Some(target.clone());
                }
                Input::Back(_) => {
                    ledger.gone.remove(&number);
                }
                Input::Gone { .. } => {
                    ledger.gone.insert(number);
                }
                _ => {}
            }
            match &input {
                Input::Talk(false) => ledger.finished |= ledger.live.is_some(),
                Input::Gone { target, .. } => {
                    ledger.finished &= ledger.target.as_ref() != Some(target);
                }
                Input::Voice {
                    epoch,
                    event: Voice::Ended(_),
                } if ledger.live == Some(*epoch) => ledger.finished = false,
                _ => {}
            }
            ledger.answering = match &input {
                Input::Answered { command, .. } => Some(*command),
                _ => None,
            };
            let touched = input == Input::Touched;
            played.push(input.clone());
            for effect in companion.step(input) {
                opened += usize::from(matches!(effect, Effect::Open { .. }));
                late += usize::from(matches!(effect, Effect::Record { .. }));
                let judged = ledger.judge(&effect);
                if let (Some(command), Some(epoch)) =
                    (command(std::slice::from_ref(&effect)), ledger.live)
                {
                    ledger.asked.insert(command, epoch);
                }
                assert_eq!(judged, Ok(()), "run {run}: {effect:?} after {played:?}");
            }
            assert!(!touched || ledger.lease.is_none(), "run {run}: {played:?}");
        }
    }
    // The runs got where the rules matter.
    assert!(
        opened > 1_000 && late > 50 && played_samples > 0,
        "opened {opened}, late {late}, played {played_samples}"
    );
}

#[test]
fn the_ledger_finds_planted_faults() {
    let open = |epoch, number| Effect::Open {
        epoch: Epoch(epoch),
        target: agent(number),
    };
    let started = || {
        let mut ledger = Ledger {
            target: Some(agent(1)),
            ..Ledger::default()
        };
        assert_eq!(ledger.judge(&open(1, 1)), Ok(()));
        ledger
    };
    let misrouted = Effect::Submit {
        command: CommandId(1),
        target: agent(2),
        text: format!("{:?}", Epoch(1)),
    };
    let stale = Effect::Silence(Epoch(2));
    let unleased = Effect::Perform {
        lease: Lease(1),
        act: String::new(),
    };
    // An answer that nobody asked for in this context.
    let unasked = Effect::Tell {
        epoch: Epoch(1),
        text: String::new(),
    };
    for fault in [unasked, open(2, 1), open(2, 2), misrouted, stale, unleased] {
        assert!(started().judge(&fault).is_err(), "{fault:?}");
    }
}
