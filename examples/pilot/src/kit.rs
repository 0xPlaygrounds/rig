//! The test kit: the rig agent with plugins, and everything around it, the
//! user, the models, the tools and the clock, in the test's hands. Tests
//! speak only of what a user, a model or a tool sees; `KIT.md` is the guide.
//!
//! Nothing here depends on the machine's clock: every act of a [`Run`] is
//! followed until the app has nothing left to do, and time passes only in
//! [`Run::wait`]. A failing test prints the run's transcript.
#![allow(
    dead_code,
    unused_imports,
    reason = "each plugin's tests use a part of it"
)]

use std::collections::BTreeMap;
use std::fmt::Display;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, MutexGuard};
use std::time::{Duration, Instant};

use rig_harness::harness_protocol::SessionId;
use rig_harness::prelude::{App, Plugin};
use rig_harness_test_support::{scratch_dir, scratch_home};
use rig_tools::process;

mod companions;
#[cfg(test)]
mod delivery;
mod desk;
mod kernel;
mod plain;
#[path = "../../../crates/rig-ecs/tests/laws/pools.rs"]
mod pools;
mod tests;

pub(crate) use companions::{Companion, Until, What};
pub(crate) use desk::{Outside, State};
pub(crate) use kernel::Ended;
pub(crate) use plain::{Asked, Choice, Line, Question, Reply, Section, count, result_of};
pub(crate) use serde_json::json;

use desk::Desk;
use kernel::{Kernel, Setup};

/// A step of the app's clock.
const STEP: Duration = Duration::from_millis(100);
/// How many frames in a row must find nothing to do.
const QUIET: usize = 3;
/// The most frames an act may need.
const FRAMES: usize = 5000;
/// How long a thread of the app's own, such as a file tool's, may take.
const PATIENCE: Duration = Duration::from_secs(20);

/// The session's first agent.
pub(crate) const MAIN: &str = "main";

/// What a run starts from: plugins, settings, models, tools and files.
///
/// It has the models `own` (every agent's), `strong` and `helper`, named
/// `kit/own` and so on to a plugin; the real tools `read`, `write` and
/// `edit`; and the scripted ones `shell {command}`, which may change
/// something, and `grep {query}`, which only reads. A `shell` whose command
/// is `rm <files>` removes them when it ends well.
pub(crate) struct Kit {
    name: String,
    setup: Setup,
    desk: Desk,
}

impl Kit {
    /// A kit for the test `name`, such as `p13-continue`: a new session in
    /// an empty directory.
    pub(crate) fn new(name: &str) -> Self {
        let dir = scratch_dir(&format!("pilot-{name}"));
        let setup = Setup {
            home: scratch_home(&format!("pilot-{name}-home")),
            session: SessionId::generate(),
            dir: dir.clone(),
            settings: String::new(),
            flags: Vec::new(),
            prompt: String::new(),
            person: true,
            models: ["own", "strong", "helper"].map(str::to_owned).to_vec(),
            tools: Vec::new(),
            add: Vec::new(),
        };
        let desk = Desk::new(dir);
        let name = name.to_owned();
        let kit = Self { name, setup, desk };
        kit.changing_tool("shell", "command")
            .reading_tool("grep", "query")
    }

    /// Adds the plugin `P`, as the user's settings turn it on.
    pub(crate) fn plugin<P: Plugin + Default>(self) -> Self {
        self.setup(|app| rig_harness::load::<P>(app, "pilot", ""))
    }

    /// Adds what `add` does to each app of the run, after what was added
    /// before; for a plugin that a test gives something, such as a tracker.
    pub(crate) fn setup(mut self, add: impl Fn(&mut App) + 'static) -> Self {
        self.setup.add.push(Rc::new(add));
        self
    }

    pub(crate) fn with(self, companion: Companion) -> Self {
        self.setup(move |app| {
            app.add_plugins(companion.clone());
        })
    }

    /// Adds to the user's `settings.toml`.
    pub(crate) fn settings(mut self, toml: &str) -> Self {
        self.setup.settings.push_str(toml);
        self.setup.settings.push('\n');
        self
    }

    /// After how many seconds the app reminds an agent of a call that is
    /// not finished; 15 unless set.
    pub(crate) fn reminds_after(self, secs: u64) -> Self {
        self.settings(&format!("[tools]\npatience_secs = {secs}"))
    }

    /// Starts the app with the option `--name value`, which a plugin takes.
    pub(crate) fn option(mut self, name: &str, value: Option<&str>) -> Self {
        let option = (name.to_owned(), value.map(str::to_owned));
        self.setup.flags.push(option);
        self
    }

    /// Adds `text` to the instructions of every agent.
    pub(crate) fn instructions(mut self, text: &str) -> Self {
        self.setup.prompt.push_str(text);
        self.setup.prompt.push('\n');
        self
    }

    /// Nobody is there to answer a question or pick from a list.
    pub(crate) fn nobody_there(mut self) -> Self {
        self.setup.person = false;
        self
    }

    /// Adds the scripted model `kit/<name>`.
    pub(crate) fn model(mut self, name: &str) -> Self {
        self.setup.models.push(name.to_owned());
        self
    }

    /// Adds a tool that only reads and takes the text `argument`.
    pub(crate) fn reading_tool(self, name: &str, argument: &str) -> Self {
        self.tool(name, argument, false)
    }

    /// Adds a tool that may change something and takes the text `argument`.
    pub(crate) fn changing_tool(self, name: &str, argument: &str) -> Self {
        self.tool(name, argument, true)
    }

    fn tool(mut self, name: &str, argument: &str, changes: bool) -> Self {
        let tool = (name.to_owned(), argument.to_owned(), changes);
        self.setup.tools.push(tool);
        self
    }

    /// The scripted tool `name` answers each call at once, with what `with`
    /// makes of its arguments' JSON, rather than when the test says.
    pub(crate) fn at_once(
        self,
        name: &str,
        with: impl Fn(&str) -> String + Send + Sync + 'static,
    ) -> Self {
        self.desk.answer_at_once(name, Arc::new(with));
        self
    }

    /// Something a plugin asks and the test answers, as it does a tool.
    pub(crate) fn outside(&self, name: &str) -> Outside {
        let (name, desk) = (name.to_owned(), self.desk.clone());
        Outside { name, desk }
    }

    /// Puts a file in the directory the agent works in.
    pub(crate) fn file(self, path: &str, text: &str) -> Self {
        write(self.setup.dir.join(path), text);
        self
    }

    /// The file that lists the process groups the app owns, as the launcher
    /// has one to end what an agent left.
    fn groups(&self) -> PathBuf {
        self.setup.home.root().join("groups")
    }

    /// Starts the app on the session.
    pub(crate) fn start(self) -> Run {
        let pools = pools::take_pools();
        fs::create_dir_all(self.setup.home.root()).ok();
        process::record_groups(self.groups(), []);
        let kernel = Kernel::open(&self.setup, &self.desk);
        let mut run = Run {
            kit: self,
            kernel: Some(kernel),
            ended: None,
            ticks: BTreeMap::new(),
            only_until: None,
            _pools: pools,
        };
        run.settle();
        run
    }
}

fn write(path: PathBuf, text: &str) {
    let folder = path.parent().map(fs::create_dir_all);
    let written = folder.is_none_or(|made| made.is_ok()) && fs::write(&path, text).is_ok();
    assert!(written, "could not write {}", path.display());
}

#[track_caller]
#[allow(clippy::panic, reason = "how a test fails")]
fn fail(name: &str, why: impl Display) -> ! {
    panic!("{name}: {why}")
}

/// The running agent. Every act runs the app until it has nothing left to do
/// but wait, for the user, a model, a tool or the clock.
pub(crate) struct Run {
    kit: Kit,
    /// `None` between two apps of the session.
    kernel: Option<Kernel>,
    ended: Option<Ended>,
    /// The places ticked in a question, by its title, once the user changed
    /// any.
    ticks: BTreeMap<String, Vec<usize>>,
    /// What ends the act under way before the app is at rest.
    only_until: Option<Rc<dyn Fn(&mut Self) -> bool>>,
    _pools: MutexGuard<'static, ()>,
}

impl Run {
    #[track_caller]
    fn fail(&self, why: impl Display) -> ! {
        fail(&self.kit.name, why)
    }

    #[track_caller]
    fn must(&self, done: bool, why: impl Display) {
        if !done {
            self.fail(why);
        }
    }

    #[track_caller]
    fn kernel(&mut self) -> &mut Kernel {
        match &mut self.kernel {
            Some(kernel) => kernel,
            None => fail(&self.kit.name, "the app does not run"),
        }
    }

    /// Runs frames until nothing happens any more.
    #[track_caller]
    fn settle(&mut self) {
        let (mut quiet, mut frames) = (0, 0);
        let mut waits_since = Instant::now();
        while quiet < QUIET && self.kernel().ended.is_none() && !self.reached() {
            frames += 1;
            self.must(frames < FRAMES, "the app never comes to rest");
            if self.kernel().frame(Duration::ZERO) {
                (quiet, waits_since) = (0, Instant::now());
            } else if self.kernel().working() > 0 {
                let long = waits_since.elapsed() > PATIENCE;
                self.must(
                    !long,
                    "a task that neither the test nor the clock ends still runs",
                );
                self.kernel().nap();
                (quiet, frames) = (0, frames - 1);
            } else {
                quiet += 1;
            }
        }
        self.ended = self.kernel().ended.clone();
    }

    /// Whether the act under way got as far as it was to.
    fn reached(&mut self) -> bool {
        let only_until = self.only_until.clone();
        only_until.is_some_and(|reached| reached(self))
    }

    /// Does `act`, but follows the app only until `reached`, rather than
    /// until it is at rest: to act while a command of a plugin's still runs.
    /// The next act follows it on. It fails when the app comes to rest
    /// first, or the command ends.
    #[track_caller]
    pub(crate) fn act_until(
        &mut self,
        what: &str,
        reached: impl Fn(&mut Self) -> bool + 'static,
        act: impl FnOnce(&mut Self),
    ) {
        self.only_until = Some(Rc::new(reached));
        act(self);
        let reached = self.reached();
        self.only_until = None;
        self.must(
            reached,
            format!("the app came to rest, and not yet: {what}"),
        );
    }

    /// The process groups the app started that still run, by id.
    pub(crate) fn processes(&self) -> Vec<u32> {
        let listed = fs::read_to_string(self.kit.groups()).unwrap_or_default();
        listed
            .lines()
            .filter_map(|id| id.trim().parse().ok())
            .collect()
    }

    /// The processes that still run once those stopped had time to end; they
    /// are killed then.
    fn leftovers(&self) -> Vec<u32> {
        let since = Instant::now();
        while !self.processes().is_empty() && since.elapsed() < PATIENCE {
            std::thread::sleep(Duration::from_millis(10));
        }
        let left = self.processes();
        left.iter().for_each(|group| process::kill_group_of(*group));
        left
    }

    /// Waits, on the machine's clock, until no process of the app runs: one
    /// that was stopped has a moment to end.
    #[track_caller]
    pub(crate) fn processes_end(&mut self) {
        let left = self.leftovers();
        self.must(
            left.is_empty(),
            format!("processes outlive their work: {left:?}"),
        );
    }

    // The user.

    /// The user types `text` to the main agent and sends it: a message that
    /// steers a running turn, a command such as `/perf`, or the answer to a
    /// question that takes text.
    #[track_caller]
    pub(crate) fn say(&mut self, text: &str) {
        self.say_to(MAIN, text);
    }

    #[track_caller]
    pub(crate) fn say_to(&mut self, agent: &str, text: &str) {
        self.kit.desk.log(format!("the user, to {agent}: {text}"));
        let sent = self.kernel().send(agent, text, false);
        self.must(sent, format!("there is no agent {agent}"));
        self.settle();
    }

    /// The user queues `text` for after the running turn.
    #[track_caller]
    pub(crate) fn queue(&mut self, text: &str) {
        self.kit.desk.log(format!("the user queues: {text}"));
        let sent = self.kernel().send(MAIN, text, true);
        self.must(sent, "there is no main agent");
        self.settle();
    }

    /// The user stops the main agent, and what works for it.
    #[track_caller]
    pub(crate) fn stop(&mut self) {
        self.stop_agent(MAIN);
    }

    #[track_caller]
    pub(crate) fn stop_agent(&mut self, agent: &str) {
        self.kit.desk.log(format!("the user stops {agent}"));
        let stopped = self.kernel().stop(agent);
        self.must(stopped, format!("there is no agent {agent}"));
        self.settle();
    }

    /// The user starts another agent of their own, on the model `own`.
    #[track_caller]
    pub(crate) fn add_agent(&mut self, name: &str) {
        let added = self.kernel().add_agent(name);
        self.must(added, format!("no agent {name} was made"));
        self.settle();
    }

    /// The questions and lists open, the oldest first.
    #[track_caller]
    pub(crate) fn questions(&mut self) -> Vec<Question> {
        let open = self.kernel().questions();
        let open: Vec<_> = open.into_iter().map(|(_, question)| question).collect();
        let ticked = open.into_iter().map(|mut question| {
            if let Some(ticks) = self.ticks.get(&question.title) {
                for (at, choice) in question.choices.iter_mut().enumerate() {
                    choice.ticked = ticks.contains(&at);
                }
            }
            question
        });
        ticked.collect()
    }

    /// The oldest question open.
    #[track_caller]
    pub(crate) fn question(&mut self) -> Question {
        let first = self.questions().into_iter().next();
        first.unwrap_or_else(|| self.fail("no question is open"))
    }

    /// The place of the choice of the oldest question that reads `text`, or
    /// else whose text holds it.
    #[track_caller]
    fn choice(&mut self, text: &str) -> usize {
        let Question { choices, title, .. } = self.question();
        let is = choices.iter().position(|it| it.text == text);
        let is = is.or_else(|| choices.iter().position(|it| it.text.contains(text)));
        is.unwrap_or_else(|| self.fail(format!("{title:?} offers no {text:?}: {choices:?}")))
    }

    /// The user takes the choice that says `text` in the oldest question.
    #[track_caller]
    pub(crate) fn choose(&mut self, text: &str) {
        let at = self.choice(text);
        self.answer(Some((vec![at], None)), format!("takes {text}"));
    }

    /// The same, with a note typed beside it.
    #[track_caller]
    pub(crate) fn choose_with(&mut self, text: &str, note: &str) {
        let at = self.choice(text);
        let chosen = (vec![at], Some(note.to_owned()));
        self.answer(Some(chosen), format!("takes {text}, noting: {note}"));
    }

    /// The user ticks, or unticks, the choice that says `text` in the oldest
    /// question; [`confirm`](Self::confirm) answers it.
    #[track_caller]
    pub(crate) fn tick(&mut self, text: &str, on: bool) {
        let at = self.choice(text);
        let question = self.question();
        let ticked = question.choices.iter().enumerate();
        let ticked = ticked.filter(|(_, choice)| choice.ticked).map(|(at, _)| at);
        let mut ticks: Vec<_> = ticked.filter(|it| *it != at).collect();
        if on {
            ticks.push(at);
            ticks.sort_unstable();
        }
        self.ticks.insert(question.title, ticks);
    }

    /// The user answers the oldest question with what is ticked, and a note
    /// unless it is empty.
    #[track_caller]
    pub(crate) fn confirm(&mut self, note: &str) {
        let choices = self.question().choices;
        let ticked = choices.iter().enumerate();
        let ticked = ticked.filter(|(_, choice)| choice.ticked);
        let (places, texts): (Vec<_>, Vec<_>) = ticked
            .map(|(at, choice)| (at, choice.text.as_str()))
            .unzip();
        let said = format!("confirms {texts:?}, noting: {note}");
        let note = (!note.is_empty()).then(|| note.to_owned());
        self.answer(Some((places, note)), said);
    }

    /// The user closes the oldest question without an answer.
    #[track_caller]
    pub(crate) fn close_question(&mut self) {
        self.answer(None, "closes it".to_owned());
    }

    /// The user answers, too late, the question that went last, with all its
    /// choices ticked, or the first if it takes one.
    #[track_caller]
    pub(crate) fn confirm_late(&mut self) {
        let gone = self.kernel().gone();
        let Some((entity, question)) = gone else {
            self.fail("no question went");
        };
        let title = question.title;
        self.kit
            .desk
            .log(format!("the user answers {title:?} too late"));
        let many = if question.several {
            question.choices.len()
        } else {
            1
        };
        self.kernel()
            .pick(entity, Some(((0..many).collect(), None)));
        self.settle();
    }

    #[track_caller]
    fn answer(&mut self, chosen: Option<(Vec<usize>, Option<String>)>, said: String) {
        let first = self.kernel().questions().into_iter().next();
        let Some((entity, question)) = first else {
            self.fail("no question is open");
        };
        let title = question.title;
        self.kit
            .desk
            .log(format!("the user, asked {title:?}, {said}"));
        self.ticks.remove(&title);
        self.kernel().pick(entity, chosen);
        self.settle();
    }

    // What the user sees.

    /// The conversation of the main agent.
    #[track_caller]
    pub(crate) fn conversation(&mut self) -> Vec<Line> {
        self.conversation_of(MAIN)
    }

    #[track_caller]
    pub(crate) fn conversation_of(&mut self, agent: &str) -> Vec<Line> {
        self.kernel().conversation(agent)
    }

    /// What the user was told since the app started.
    #[track_caller]
    pub(crate) fn notices(&mut self) -> Vec<String> {
        self.kernel().notices()
    }

    /// How many notices say `text`.
    #[track_caller]
    pub(crate) fn told(&mut self, text: &str) -> usize {
        let notices = self.notices();
        notices
            .iter()
            .filter(|notice| notice.contains(text))
            .count()
    }

    /// What was put back in the input and not sent since.
    #[track_caller]
    pub(crate) fn input(&mut self) -> String {
        self.kernel().input()
    }

    /// The text of the main agent's last reply that streamed in the running
    /// turn, as far as it came.
    #[track_caller]
    pub(crate) fn streaming(&mut self) -> String {
        self.kernel().streaming(MAIN)
    }

    /// Whether the user can see `text` anywhere: in the conversation, a
    /// notice, an open question, the reply that streams or the input.
    #[track_caller]
    pub(crate) fn sees(&mut self, text: &str) -> bool {
        count(&self.conversation(), text) > 0
            || self.told(text) > 0
            || self.questions().iter().any(|question| question.says(text))
            || self.streaming().contains(text)
            || self.input().contains(text)
    }

    /// The agents there are, the oldest first.
    #[track_caller]
    pub(crate) fn agents(&mut self) -> Vec<String> {
        self.kernel().agents()
    }

    /// Whether a turn of the main agent runs.
    #[track_caller]
    pub(crate) fn busy(&mut self) -> bool {
        self.busy_agent(MAIN)
    }

    #[track_caller]
    pub(crate) fn busy_agent(&mut self, agent: &str) -> bool {
        self.kernel().busy(agent)
    }

    /// How each turn of the main agent ended since the app started:
    /// `answered`, `failed: <why>` or `stopped: <why>`.
    #[track_caller]
    pub(crate) fn turns(&mut self) -> Vec<String> {
        self.kernel().turns(MAIN)
    }

    /// The tokens in and out that count since the app started, by model.
    #[track_caller]
    pub(crate) fn used(&mut self) -> BTreeMap<String, (u64, u64)> {
        self.kernel().used()
    }

    // The models.

    /// Every request `model` got, over all apps of the run, in order.
    pub(crate) fn asked(&self, model: &str) -> Vec<Asked> {
        let requests = self.kit.desk.requests().into_iter();
        let of_model = requests.filter(|(asked, _)| asked.model == model);
        of_model.map(|(asked, _)| asked).collect()
    }

    /// The last request `model` got.
    #[track_caller]
    pub(crate) fn last_asked(&self, model: &str) -> Asked {
        let last = self.asked(model).pop();
        last.unwrap_or_else(|| self.fail(format!("{model} got no request")))
    }

    /// How many requests of `model` wait for an answer.
    pub(crate) fn waiting(&self, model: &str) -> usize {
        let requests = self.kit.desk.requests().into_iter();
        let open = |(asked, state): &(Asked, State)| asked.model == model && *state == State::Open;
        requests.filter(open).count()
    }

    /// `model` gives `replies` to its next requests, each at once.
    pub(crate) fn will(&self, model: &str, replies: impl IntoIterator<Item = Reply>) {
        self.kit.desk.script(model, replies.into_iter().collect());
    }

    /// `model` answers its oldest open request, after what it streamed.
    #[track_caller]
    pub(crate) fn reply(&mut self, model: &str, reply: Reply) {
        self.reply_about(model, "", reply);
    }

    /// `model` answers its oldest open request with a message that says
    /// `about`.
    #[track_caller]
    pub(crate) fn reply_about(&mut self, model: &str, about: &str, reply: Reply) {
        let done = self.kit.desk.reply(model, about, State::Open, &reply);
        self.must(
            done,
            format!("no request to {model} about {about:?} is open"),
        );
        self.settle();
    }

    /// `model` streams a piece of its reply to its oldest open request.
    #[track_caller]
    pub(crate) fn stream(&mut self, model: &str, text: &str) {
        let done = self.kit.desk.stream(model, text);
        self.must(done, format!("no request to {model} is open"));
        self.settle();
    }

    /// `model` answers, too late, its oldest request that was given up, such
    /// as by a stop.
    #[track_caller]
    pub(crate) fn reply_late(&mut self, model: &str, reply: Reply) {
        let done = self.kit.desk.reply(model, "", State::GivenUp, &reply);
        self.must(done, format!("no request to {model} was given up"));
        self.settle();
    }

    // The tools, and what else is outside.

    /// The calls of `tool` that started, over all apps of the run, as their
    /// arguments' JSON, each with where it stands. A file tool's is
    /// [`State::Answered`] from the start.
    pub(crate) fn started(&self, tool: &str) -> Vec<(String, State)> {
        self.kit.desk.jobs(tool)
    }

    /// How many calls of `tool` were cancelled.
    pub(crate) fn cancelled(&self, tool: &str) -> usize {
        let calls = self.started(tool).into_iter();
        calls.filter(|(_, state)| *state == State::GivenUp).count()
    }

    /// The oldest open call of the scripted `tool`, or question to an
    /// [`Outside`] of that name, is answered with `said`.
    #[track_caller]
    pub(crate) fn finish(&mut self, tool: &str, said: &str) {
        self.finish_about(tool, "", Ok(said));
    }

    /// The same, failing for `why`.
    #[track_caller]
    pub(crate) fn fail_call(&mut self, tool: &str, why: &str) {
        self.finish_about(tool, "", Err(why));
    }

    /// The same, for the oldest one whose arguments say `about`.
    #[track_caller]
    pub(crate) fn finish_about(&mut self, tool: &str, about: &str, with: Result<&str, &str>) {
        let done = self.kit.desk.finish(tool, about, with);
        self.must(done, format!("no call of {tool} about {about:?} is open"));
        self.settle();
    }

    /// The text of a file in the agent's directory, if it is there.
    pub(crate) fn file(&self, path: &str) -> Option<String> {
        fs::read_to_string(self.kit.setup.dir.join(path)).ok()
    }

    /// Someone else writes a file in the agent's directory.
    #[track_caller]
    pub(crate) fn write_file(&mut self, path: &str, text: &str) {
        self.kit.desk.log(format!("someone writes {path}: {text}"));
        write(self.kit.setup.dir.join(path), text);
        self.settle();
    }

    #[track_caller]
    pub(crate) fn remove_file(&mut self, path: &str) {
        self.kit.desk.log(format!("someone removes {path}"));
        fs::remove_file(self.kit.setup.dir.join(path)).ok();
        self.settle();
    }

    // The clock, and the app's life.

    /// So many seconds pass on the app's clock.
    #[track_caller]
    pub(crate) fn wait(&mut self, secs: u64) {
        self.wait_ms(secs * 1000);
    }

    /// So many milliseconds pass, in steps of 100.
    #[track_caller]
    pub(crate) fn wait_ms(&mut self, millis: u64) {
        let mut left = Duration::from_millis(millis);
        while left > Duration::ZERO && self.ended.is_none() && !self.reached() {
            let step = left.min(STEP);
            left -= step;
            if self.kernel().frame(step) {
                self.settle();
            }
        }
        self.settle();
    }

    /// Time passes until `done`, at most `secs` seconds: for what comes
    /// through another thread, such as a change of a file that is watched.
    #[track_caller]
    pub(crate) fn wait_until(&mut self, secs: u64, what: &str, done: impl Fn(&mut Self) -> bool) {
        for _ in 0..secs * 10 {
            if done(self) {
                return;
            }
            self.kernel().nap();
            self.wait_ms(100);
        }
        let done = done(self);
        self.must(done, format!("after {secs} s, not yet: {what}"));
    }

    /// How the app ended, if it did.
    pub(crate) fn ended(&self) -> Option<Ended> {
        self.ended.clone()
    }

    /// The user quits, or, when nobody is there, the run ends as its work is
    /// done; how it ended. The app is gone then.
    #[track_caller]
    pub(crate) fn quit(&mut self) -> Ended {
        if self.ended.is_none() {
            self.kit.desk.log("the app is asked to quit");
            self.kernel().quit();
            self.settle();
        }
        let ended = self.ended.clone();
        let ended = ended.unwrap_or_else(|| self.fail("the app does not quit"));
        self.close();
        ended
    }

    /// The app is killed.
    #[track_caller]
    pub(crate) fn kill(&mut self) {
        self.kit.desk.log("the app is killed");
        self.close();
    }

    fn close(&mut self) {
        self.tell_conversations();
        if let Some(kernel) = self.kernel.take() {
            kernel.end();
        }
        self.kit.desk.gone(false);
        self.ticks.clear();
        self.processes_end();
    }

    /// Starts the app again on the same session, after a
    /// [`kill`](Self::kill) or a [`quit`](Self::quit).
    #[track_caller]
    pub(crate) fn restart(&mut self) {
        self.restart_with(|kit| kit);
    }

    /// The same, on what `change` makes of the kit, such as with one more
    /// plugin.
    #[track_caller]
    pub(crate) fn restart_with(&mut self, change: impl FnOnce(Kit) -> Kit) {
        self.must(self.kernel.is_none(), "the app still runs");
        self.kit.desk.log("the app starts again");
        let kit = Kit {
            name: self.kit.name.clone(),
            setup: self.kit.setup.clone(),
            desk: self.kit.desk.clone(),
        };
        self.kit = change(kit);
        self.ended = None;
        self.kernel = Some(Kernel::open(&self.kit.setup, &self.kit.desk));
        self.settle();
    }

    /// Starts an app on a new session of the same user, in the same
    /// directory, on what `change` makes of the kit.
    #[track_caller]
    pub(crate) fn new_session(&mut self, change: impl FnOnce(Kit) -> Kit) {
        self.kit.desk.gone(true);
        self.restart_with(|mut kit| {
            kit.setup.session = SessionId::generate();
            change(kit)
        });
    }

    /// The session's id, such as for an option that names it.
    pub(crate) fn session(&self) -> String {
        self.kit.setup.session.to_string()
    }

    /// Puts every agent's conversation, as it is now, in the transcript.
    fn tell_conversations(&mut self) {
        let Some(kernel) = &mut self.kernel else {
            return;
        };
        for agent in kernel.agents() {
            let lines = kernel.conversation(&agent).into_iter();
            let lines: String = lines.map(|line| format!("\n  {line}")).collect();
            let said = format!("the conversation of {agent}, as the app goes:{lines}");
            self.kit.desk.log(said);
        }
    }

    /// All that was seen from outside so far, one thing after another.
    pub(crate) fn transcript(&self) -> String {
        self.kit.desk.transcript()
    }
}

/// The whole transcript: shown when the test fails, and written to
/// `$PILOT_TRANSCRIPTS/<name>.txt` when that names a directory. One that
/// cannot be written fails the test: it would pass for a silent plugin.
impl Drop for Run {
    fn drop(&mut self) {
        let failed = std::thread::panicking();
        if failed {
            let story = self.transcript();
            eprintln!("\nTRANSCRIPT of {}\n{story}", self.kit.name);
        } else {
            self.tell_conversations();
        }
        if let Some(kernel) = self.kernel.take() {
            kernel.end();
        }
        let left = self.leftovers();
        if !failed && !left.is_empty() {
            eprintln!("\nTRANSCRIPT of {}\n{}", self.kit.name, self.transcript());
            self.fail(format!("processes outlive the run: {left:?}"));
        }
        let Some(dir) = std::env::var_os("PILOT_TRANSCRIPTS") else {
            return;
        };
        let file = PathBuf::from(dir).join(format!("{}.txt", self.kit.name));
        if let Err(why) = fs::write(&file, self.transcript() + "\n") {
            let why = format!("no transcript in {}: {why}", file.display());
            // A second panic would hide the first.
            if failed {
                eprintln!("{why}");
            } else {
                self.fail(why);
            }
        }
    }
}
