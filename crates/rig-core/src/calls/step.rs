//! One call: what it asks for, how far it is, and what its model was told.

use super::repeat::TOGETHER;
use super::*;

/// Whether a person has to agree to each call of a tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Approval {
    /// Each call waits for a yes of its own, equal ones too: see [`Act::Ask`].
    Needed,
    /// A call runs on the model's word alone.
    NotNeeded,
}

/// What a person made of the question whether a call may run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Consent {
    /// They agreed.
    Granted,
    /// They said no: who, and why, as the model reads it, such as `The counter said no: the
    /// total is wrong.` An equal call that waited for the answer does not ask them again.
    Declined(String),
    /// Nobody answered. The model is told just that, and an equal call that waited asks.
    Unanswered,
}

/// What a host knows of a tool when one of its calls comes. It has no default: whether a tool
/// that may change something needs a person's yes is said where it is declared.
///
/// ```compile_fail
/// let pay = rig_core::calls::Kind { keyed: true, ..Default::default() };
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Kind {
    /// It changes nothing.
    #[serde(default)]
    pub reads: bool,
    /// Its calls do not affect each other, whatever their arguments, as those of a shell.
    #[serde(default)]
    pub independent: bool,
    /// Where all calls of this name take effect one after the other, those that read too, as
    /// on a screen. Without one, only the changes of one tool do.
    #[serde(default)]
    pub lane: Option<String>,
    /// Whether a person has to agree to each call.
    pub approval: Approval,
    /// How long they have to answer. Then it is [`Consent::Unanswered`]. For ever if not said.
    #[serde(default)]
    pub answer_within: Option<Duration>,
    /// The model may give [`AFTER`]: only with the latest key of an equal call does a repeat
    /// run.
    #[serde(default)]
    pub keyed: bool,
    /// What makes two requests to the tool the same, where that is not equal arguments: such
    /// as the date of a booking, whatever its wording.
    #[serde(default)]
    pub identity: Option<String>,
    /// How long it may take. The record sees to it: then nobody knows what became of the call,
    /// the model is told so, and later calls go on. The tool may go on too, and its end is told
    /// when it comes. So it has to be longer than what the tool itself gives a request: a tool
    /// that knows better says so in time.
    #[serde(default)]
    pub limit: Option<Duration>,
}

impl Kind {
    /// A tool that changes nothing, and that nobody is asked about.
    pub fn reads() -> Self {
        Self {
            reads: true,
            ..Self::changes(Approval::NotNeeded)
        }
    }

    /// A tool that may change something.
    pub fn changes(approval: Approval) -> Self {
        Self {
            reads: false,
            independent: false,
            lane: None,
            approval,
            answer_within: None,
            keyed: false,
            identity: None,
            limit: None,
        }
    }
}

/// What came of a call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    /// It was done, or read. This is the answer.
    Done(String),
    /// Nothing was done, and why.
    NotRun(String),
    /// Nobody knows whether it was done, and why.
    Unknown(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Phase {
    /// It waits for an equal call before it, or is about to be decided on.
    New,
    /// It is a wish of its own. It may wait for others of its tool.
    Queued,
    /// The person is asked.
    Held,
    Running,
    Ended(End),
}

/// The provider's place for an answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Slot {
    pub(super) reply: u64,
    pub(super) call: String,
}

/// When the model was last told how a call ended, and what is known to have come of that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Told {
    pub(super) link: u32,
    pub(super) at: Duration,
    /// How often on this connection.
    pub(super) times: u8,
    /// In the setup of the connection.
    pub(super) opening: bool,
    /// The person spoke over it, or the reply that had read it broke off.
    pub(super) disturbed: bool,
    /// It was sent into a question that nobody had answered: the next reply proves nothing.
    #[serde(default)]
    pub(super) doubtful: bool,
    /// The model spoke since.
    pub(super) answered: bool,
    /// A whole reply came of it.
    pub(super) taken: bool,
    /// The host was told that nothing shows it was taken.
    pub(super) reported: bool,
}

/// The one record of a call. A host saves it whole.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub(super) id: u64,
    pub(super) tool: String,
    pub(super) args: Value,
    pub(super) kind: Kind,
    pub(super) phase: Phase,
    /// The call it answers, and the connection that made it.
    pub(super) made_by: Slot,
    pub(super) link: u32,
    /// The provider waits for an answer there.
    #[serde(skip)]
    pub(super) slot: Option<Slot>,
    pub(super) asked_at: Duration,
    /// When it was asked for or, if it needed that, approved; when it began; and when it
    /// ended, in the order of all that happened.
    pub(super) allowed: u64,
    /// The person agreed to it.
    pub(super) granted: bool,
    pub(super) began: Option<u64>,
    pub(super) began_at: Duration,
    pub(super) ended: Option<u64>,
    pub(super) ended_at: Duration,
    /// It is not wanted any more. / Its tool is to be asked to stop. / The person said no.
    pub(super) off: bool,
    pub(super) to_stop: bool,
    pub(super) declined: bool,
    /// Its end is unknown only because it took too long: it still runs.
    #[serde(default)]
    pub(super) overdue: bool,
    /// The equal changes that it may repeat, as the model that asked may not know their end.
    pub(super) suspects: Vec<u64>,
    /// The other changes of its tool that the model may not know of.
    pub(super) unseen: Vec<u64>,
    /// It was not run, because of these.
    pub(super) repeats: Vec<u64>,
    /// It quoted a key that was used before.
    pub(super) quoted_spent: bool,
    /// The connection whose model was last told its key, with its end or with a refusal.
    #[serde(default)]
    pub(super) key_on: Option<u32>,
    /// The call that used its key.
    pub(super) used_by: Option<u64>,
    pub(super) told: Option<Told>,
    /// The model was told that it is not finished.
    #[serde(default)]
    pub(super) receipt: bool,
}

impl Step {
    pub(super) fn new(
        id: u64,
        tool: String,
        args: Value,
        kind: Kind,
        slot: Slot,
        link: u32,
        now: Duration,
    ) -> Self {
        Self {
            id,
            tool,
            args,
            kind,
            phase: Phase::New,
            made_by: slot.clone(),
            link,
            slot: Some(slot),
            asked_at: now,
            allowed: 0,
            granted: false,
            began: None,
            began_at: now,
            ended: None,
            ended_at: now,
            off: false,
            to_stop: false,
            declined: false,
            overdue: false,
            suspects: Vec::new(),
            unseen: Vec::new(),
            repeats: Vec::new(),
            quoted_spent: false,
            key_on: None,
            used_by: None,
            told: None,
            receipt: false,
        }
    }

    /// Its id in the record.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The tool.
    pub fn tool(&self) -> &str {
        &self.tool
    }

    /// Its arguments.
    pub fn args(&self) -> &Value {
        &self.args
    }

    /// What came of it, once something did.
    pub fn end(&self) -> Option<&End> {
        match &self.phase {
            Phase::Ended(end) => Some(end),
            _ => None,
        }
    }

    /// Whether it is under way.
    pub fn is_running(&self) -> bool {
        self.phase == Phase::Running
    }

    /// Whether it waits for the end of an equal call, to be decided on.
    pub fn is_undecided(&self) -> bool {
        self.phase == Phase::New
    }

    /// Whether a restart has to know of it: it may have changed something, or ended, or was
    /// promised to its model, which was not told of its end.
    pub fn is_open(&self) -> bool {
        let started = !self.kind.reads && self.began.is_some();
        // Its model may still quote its key.
        let quoted = self.kind.keyed && started && self.acts();
        quoted || self.told.is_none() && (started || self.is_ended() || self.receipt)
    }

    /// Whether its model waits for an answer in the place of the call.
    pub fn is_awaited(&self) -> bool {
        self.slot.is_some()
    }

    /// Whether it did not run, as it may repeat another call.
    pub fn is_repeat(&self) -> bool {
        !self.repeats.is_empty()
    }

    /// The call of its model that it answers: the reply and the id there.
    pub fn made_by(&self) -> (u64, &str) {
        (self.made_by.reply, &self.made_by.call)
    }

    /// The key that its answer carries, if its tool takes one and it did something, or may
    /// have.
    pub fn answer_key(&self) -> Option<String> {
        (self.kind.keyed && self.is_ended() && self.acts()).then(|| self.key())
    }

    /// The key with which a model asks for one more of what this did.
    pub fn key(&self) -> String {
        format!("k{}", self.id)
    }

    /// Whether it still lacks a yes that it needs.
    pub(super) fn lacks_yes(&self) -> bool {
        self.kind.approval == Approval::Needed && !self.granted
    }

    pub(super) fn newest(&self) -> u64 {
        self.allowed
            .max(self.began.unwrap_or(0))
            .max(self.ended.unwrap_or(0))
    }

    pub(super) fn is_ended(&self) -> bool {
        matches!(self.phase, Phase::Ended(_))
    }

    /// Whether both ask for the same action.
    pub(super) fn is_like(&self, other: &Self) -> bool {
        let same = match (&self.kind.identity, &other.kind.identity) {
            (None, None) => self.args == other.args,
            (ours, theirs) => ours == theirs,
        };
        same && self.tool == other.tool
    }

    /// Whether both were asked for in one breath, `self` first.
    pub(super) fn is_together_with(&self, other: &Self) -> bool {
        self.link == other.link
            && self.made_by.reply == other.made_by.reply
            && other.asked_at.saturating_sub(self.asked_at) <= TOGETHER
    }

    /// Whether `self`, before the other, has to be over first.
    pub(super) fn is_in_line_with(&self, other: &Self) -> bool {
        match &other.kind.lane {
            None => {
                let free = other.kind.reads || other.kind.independent || other.tool.is_empty();
                !free && !self.kind.reads && self.tool == other.tool
            }
            lane => self.kind.lane == *lane,
        }
    }

    /// Whether it changed something, may have, or may yet.
    pub(super) fn acts(&self) -> bool {
        !self.kind.reads && !matches!(self.phase, Phase::Ended(End::NotRun(_)))
    }

    /// Whether it began, and did nothing after all.
    pub(super) fn came_to_nothing(&self) -> bool {
        self.began.is_some() && matches!(self.end(), Some(End::NotRun(_)))
    }

    pub(super) fn is_sent_on(&self, link: u32) -> bool {
        self.told
            .is_some_and(|told| told.link == link && !told.disturbed)
    }

    pub(super) fn told_on(&self, link: u32) -> u8 {
        self.told
            .filter(|told| told.link == link)
            .map_or(0, |told| told.times)
    }

    pub(super) fn tell(&mut self, now: Duration, link: u32, opening: bool) {
        self.told = Some(Told {
            link,
            at: now,
            times: self.told_on(link) + 1,
            opening,
            disturbed: false,
            doubtful: false,
            answered: false,
            taken: false,
            reported: false,
        });
    }
}
