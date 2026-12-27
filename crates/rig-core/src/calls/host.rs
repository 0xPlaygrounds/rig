//! A ready host for the [`Calls`] of a live session: it saves the record, asks the person, runs
//! the tools, keeps their time limits, and tells the model what came of them.
//!
//! An application gives it a [`Desk`]: its tools, a place to save steps and a way to ask
//! somebody. It opens each connection itself, from the [`Briefing`] that the host hands it, and
//! plays and draws what [`Host::event`] returns.

use std::error::Error;
use std::future::poll_fn;
use std::ops::ControlFlow;
use std::task::Poll;

use futures::StreamExt;
use futures::stream::FuturesUnordered;

use super::*;
use crate::completion::ToolDefinition;
use crate::error::ProviderError;
use crate::live::{LiveControl, LiveMachine, LiveMedia};
use crate::session::{Clock, LinkSession};
use crate::wasm_compat::WasmBoxedFuture;

/// What an application gives its [`Host`].
pub trait Desk {
    /// Its tools, each with what the record has to know of it. The host adds [`AFTER`] to those
    /// that take a key.
    fn tools(&self) -> Vec<(ToolDefinition, Kind)>;

    /// Do what `permit` allows, once. The host polls it, and asks for no second try: what it
    /// cannot tell for sure is [`End::Unknown`]. Past its limit it still runs, and its end is
    /// told when it comes.
    fn run(&mut self, permit: Permit) -> WasmBoxedFuture<'static, End>;

    /// Ask somebody whether `call` may run. One that nobody answers in time ends as
    /// [`Consent::Unanswered`].
    fn ask(&mut self, call: &Step) -> WasmBoxedFuture<'static, Consent>;

    /// Keep `steps`, each in place of an earlier one of its id, until a restart gives them to
    /// [`Host::open`]. Nothing that follows from them happens before this returns.
    ///
    /// # Errors
    /// They are not kept. The host tells that, and tries again before it does anything else.
    fn save(&mut self, steps: Vec<Step>) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// The person called off `call`, which runs. It may end sooner. Its end is told either way.
    fn stop(&mut self, _call: &Step) {}

    /// Nothing shows that the model heard what came of `call`.
    fn unconfirmed(&mut self, _call: &Step) {}
}

/// What the setup of a connection has to hold.
#[derive(Clone, Debug, Default)]
#[must_use]
pub struct Briefing {
    /// The tools as the model is offered them.
    pub tools: Vec<ToolDefinition>,
    /// What the model has to know of earlier calls, for a machine that takes it by itself, such
    /// as [`GeminiLive::for_reconnect`](crate::providers::gemini::live::GeminiLive::for_reconnect).
    pub facts: Vec<String>,
}

impl Briefing {
    /// `instructions`, and after them the facts, for the setup of a new session.
    pub fn instructions(&self, instructions: &str) -> String {
        match self.facts.is_empty() {
            true => instructions.to_owned(),
            false => {
                let facts = self.facts.join("\n");
                format!("{instructions}\n\nOf the calls in this conversation so far:\n{facts}")
            }
        }
    }
}

/// Why a [`Host`] cannot go on.
#[derive(Debug, thiserror::Error)]
pub enum HostError {
    /// The connection failed. [`Host::reconnect`] opens another.
    #[error(transparent)]
    Link(#[from] ProviderError),
    /// The record could not be saved. Nothing goes on until it is: the next [`Host::event`] or
    /// [`Host::finish`] tries again. Wait a little before that.
    #[error("the calls could not be saved: {0}")]
    Save(#[source] Box<dyn Error + Send + Sync>),
}

/// What work off the record came to.
enum Came {
    Ended(u64, End),
    Answered(u64, Consent),
}

/// A live session and the record of its calls.
pub struct Host<M: LiveMachine, D> {
    session: LinkSession<M>,
    calls: Calls,
    desk: D,
    work: FuturesUnordered<WasmBoxedFuture<'static, Came>>,
    /// How many tools run, those over their limit too.
    running: usize,
    /// What could not be saved yet.
    unsaved: Option<Vec<Step>>,
    over: bool,
}

impl<M: LiveMachine, D: Desk> Host<M, D> {
    /// Go on from the steps that `desk` kept, at `now`, on the first connection, which
    /// `connect` opens. A program that never ran gives none.
    pub fn open(
        desk: D,
        kept: impl IntoIterator<Item = Step>,
        now: Duration,
        connect: impl FnOnce(Briefing) -> LinkSession<M>,
    ) -> Self {
        let mut calls = Calls::restored(Habits::default(), kept, now);
        let session = connect(brief(&desk, &mut calls, now));
        calls.set_habits(session.machine().capabilities().habits);
        Self {
            session,
            calls,
            desk,
            work: FuturesUnordered::new(),
            running: 0,
            unsaved: None,
            over: false,
        }
    }

    /// Open another connection once the last one is over. `connect` gets the last machine too,
    /// for one that can resume its session. Tools that run go on.
    pub fn reconnect(
        &mut self,
        now: Duration,
        connect: impl FnOnce(&M, Briefing) -> LinkSession<M>,
    ) {
        if !std::mem::replace(&mut self.over, false) {
            self.calls.closes();
        }
        let briefing = brief(&self.desk, &mut self.calls, now);
        self.session = connect(self.session.machine(), briefing);
        let habits = self.session.machine().capabilities().habits;
        self.calls.set_habits(habits);
    }

    /// The next thing that the session tells, or `None` once the connection is over. What
    /// follows for the calls is done meanwhile. Dropping the future loses nothing, so it can
    /// be raced against a microphone.
    ///
    /// # Errors
    /// See [`HostError`].
    pub async fn event(
        &mut self,
        clock: &impl Clock,
    ) -> Result<Option<LiveEvent<M::NativeEvent>>, HostError> {
        loop {
            if let Some(event) = self.session.event() {
                self.hears(clock.now(), &event);
                return Ok(Some(event));
            }
            self.acts(clock.now())?;
            if self.over {
                return Ok(None);
            }
            match self.waits(clock).await {
                None | Some(Ok(ControlFlow::Continue(()))) => {}
                Some(Ok(ControlFlow::Break(()))) => self.closes(),
                Some(Err(error)) => {
                    self.closes();
                    return Err(error.into());
                }
            }
        }
    }

    /// Wait for the calls that are under way once nobody opens another connection, such as
    /// after the caller hung up: until every tool has ended, one that is over its limit too, and
    /// every question was answered. Then see [`Calls::unknown`].
    ///
    /// A tool that never ends holds this up for ever. Dropping the future loses nothing, so bound
    /// it with a clock. Whoever drops the host cuts off what still runs.
    ///
    /// # Errors
    /// The record could not be saved. Call it again.
    pub async fn finish(&mut self, clock: &impl Clock) -> Result<(), HostError> {
        self.closes();
        loop {
            self.acts(clock.now())?;
            if self.calls.is_idle() && self.running == 0 {
                return Ok(());
            }
            let _over = self.waits(clock).await;
        }
    }

    /// Until something came, of the work or by the clock, or the session took a turn.
    async fn waits(
        &mut self,
        clock: &impl Clock,
    ) -> Option<Result<ControlFlow<()>, ProviderError>> {
        let wakes = self.calls.wakes_at(clock.now());
        let mut wakes = wakes.map(|at| clock.wait_until(at));
        poll_fn(|cx| {
            if let Poll::Ready(Some(came)) = self.work.poll_next_unpin(cx) {
                self.came(clock.now(), came);
                return Poll::Ready(None);
            }
            if !self.over
                && let Poll::Ready(turned) = self.session.poll_turn(cx, clock)
            {
                return Poll::Ready(Some(turned));
            }
            match &mut wakes {
                Some(at) => at.as_mut().poll(cx).map(|()| None),
                None => Poll::Pending,
            }
        })
        .await
    }

    /// Send what the microphone heard, or a mark of the application's own speech detector.
    ///
    /// # Errors
    /// The connection failed.
    pub fn media(&mut self, now: Duration, media: LiveMedia) -> Result<(), HostError> {
        if let LiveMedia::Activity(activity) = &media {
            self.calls.marked(now, *activity);
        }
        if !self.over && self.session.media(now, media)?.is_break() {
            self.closes();
        }
        Ok(())
    }

    /// Ask something else of the session, such as to write a text or to end.
    ///
    /// # Errors
    /// The connection failed.
    pub fn control(
        &mut self,
        now: Duration,
        control: LiveControl<M::NativeControl>,
    ) -> Result<(), HostError> {
        if !self.over && self.session.control(now, control)?.is_break() {
            self.closes();
        }
        Ok(())
    }

    /// The person wants no more of what they asked for: see [`Calls::stop`].
    pub fn stop(&mut self, now: Duration) {
        self.calls.stop(now);
    }

    /// Somebody checked the call `id`, whose end was unknown: see [`Calls::ended`].
    ///
    /// # Errors
    /// It never ran.
    pub fn checked(&mut self, now: Duration, id: u64, end: End) -> Result<(), NoLeave> {
        self.calls.ended(now, id, end)
    }

    /// The machine of the present connection, or of the last one.
    pub fn machine(&self) -> &M {
        self.session.machine()
    }

    /// The record.
    pub fn calls(&self) -> &Calls {
        &self.calls
    }

    /// What the application gave.
    pub fn desk(&mut self) -> &mut D {
        &mut self.desk
    }

    fn closes(&mut self) {
        if !std::mem::replace(&mut self.over, true) {
            self.calls.closes();
        }
    }

    fn hears(&mut self, now: Duration, event: &LiveEvent<M::NativeEvent>) {
        self.calls.hears(now, event);
        if let LiveEvent::ToolCall {
            reply,
            call,
            name,
            arguments,
        } = event
        {
            let mut args = serde_json::from_str(arguments).unwrap_or_default();
            let quotes = take_quote(&mut args);
            let asked = Asked {
                reply: *reply,
                call: call.clone(),
                tool: name.clone(),
                args,
                quotes,
            };
            // One that nobody has does nothing: see `acts`.
            let kind = self.kind(name).unwrap_or_else(Kind::reads);
            self.calls.asked(now, asked, kind);
        }
    }

    fn kind(&self, tool: &str) -> Option<Kind> {
        let tools = self.desk.tools().into_iter();
        let mut kinds = tools.filter(|(definition, _)| definition.name == *tool);
        kinds.next().map(|(_, kind)| kind)
    }

    fn came(&mut self, now: Duration, came: Came) {
        match came {
            // It had leave: its permit was used up for it.
            Came::Ended(id, end) => {
                self.running -= 1;
                let _known = self.calls.ended(now, id, end);
            }
            Came::Answered(id, consent) => self.calls.verdict(now, id, consent),
        }
    }

    /// Save `steps`, or keep them to try again.
    fn saves(&mut self, steps: Vec<Step>) -> Result<(), HostError> {
        if let Err(error) = self.desk.save(steps.clone()) {
            self.unsaved = Some(steps);
            return Err(HostError::Save(error));
        }
        self.calls.saved();
        Ok(())
    }

    fn acts(&mut self, now: Duration) -> Result<(), HostError> {
        if let Some(steps) = self.unsaved.take() {
            self.saves(steps)?;
        }
        while let Some(act) = self.calls.next(now) {
            match act {
                Act::Save(steps) => self.saves(steps)?,
                Act::Ask(id) => {
                    if let Some(step) = self.calls.step(id) {
                        let answer = self.desk.ask(step);
                        self.work
                            .push(Box::pin(async move { Came::Answered(id, answer.await) }));
                    }
                }
                Act::Run(permit) if self.kind(permit.tool()).is_none() => {
                    let end = End::NotRun("There is no such tool.".into());
                    let _known = self.calls.ended(now, permit.id(), end);
                }
                Act::Run(permit) => {
                    let id = permit.id();
                    self.running += 1;
                    let end = self.desk.run(permit);
                    self.work
                        .push(Box::pin(async move { Came::Ended(id, end.await) }));
                }
                Act::Stop(id) => {
                    if let Some(step) = self.calls.step(id) {
                        self.desk.stop(step);
                    }
                }
                Act::Tell(tells) => {
                    if self.session.tell(now, tells)?.is_break() {
                        self.closes();
                    }
                }
                Act::Unconfirmed(id) => {
                    if let Some(step) = self.calls.step(id) {
                        self.desk.unconfirmed(step);
                    }
                }
            }
        }
        Ok(())
    }
}

fn brief(desk: &impl Desk, calls: &mut Calls, now: Duration) -> Briefing {
    let tools = desk.tools().into_iter().map(|(mut tool, kind)| {
        if kind.keyed {
            offer(&mut tool.parameters);
        }
        tool
    });
    Briefing {
        tools: tools.collect(),
        facts: calls.facts(now),
    }
}

#[cfg(test)]
mod tests;
