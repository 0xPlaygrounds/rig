//! What the model reads. Every sentence here is true of the state it is written for.

use serde_json::json;

use super::repeat::Quote;
use super::step::Phase;
use super::{AFTER, Calls, End, Step};

pub(super) const UNANSWERED: &str = "It needs a person's yes, and nobody answered.";
pub(super) const CALLED_OFF: &str = "It was called off before it started.";
pub(super) const CUT_OFF: &str = "It was called off while it ran. It only read.";
pub(super) const OVERTAKEN: &str =
    "A later call of the same tool ran while it waited. Ask for it again if it is still wanted.";

/// What a tool says of [`AFTER`]. Measured with Gemini Live, 1576 calls.
pub(super) fn argument() -> serde_json::Value {
    json!({
        "type": "string",
        "description": "To do the same action again, give the key of the earlier one.",
    })
}

fn name(step: &Step) -> String {
    match step.tool.as_str() {
        "" => "your request".to_owned(),
        tool => format!("`{tool} {}`", step.args),
    }
}

impl Calls {
    /// What is said of `step` where no call waits for it, in a line of its own.
    pub(super) fn note(&self, step: &Step) -> String {
        let text = self.text(step).replace('\n', " ");
        format!(
            "About your call {}, {}: {text}",
            step.made_by.call,
            name(step)
        )
    }

    /// What is said of `step`, as things are now.
    pub(super) fn text(&self, step: &Step) -> String {
        let name = name(step);
        match &step.phase {
            Phase::New | Phase::Queued => format!(
                "{name} is not finished: it waits its turn. Its result will follow, so do not \
                 call it again for this."
            ),
            Phase::Held => format!(
                "{name} is not finished: the person is asked whether they agree. Its result will \
                 follow, so do not call it again for this."
            ),
            Phase::Running => format!(
                "{name} is not finished: it is still running. Its result will follow, so do not \
                 call it again for this."
            ),
            Phase::Ended(End::Done(text)) => match self.changed_since(step) {
                Some(change) => format!("{change} {text}"),
                None => self.with_key(step, text) + &self.earlier(step),
            },
            Phase::Ended(End::Unknown(why)) => format!(
                "It is unknown whether {name} was done. Do not take it for done, nor for not \
                 done. {why}{}",
                self.key_of(step)
            ),
            Phase::Ended(End::NotRun(why)) if step.repeats.is_empty() => {
                format!("{name} was not done. {why}{}", self.earlier(step))
            }
            Phase::Ended(End::NotRun(_)) => self.refusal(step),
        }
    }

    /// An object takes the key as a field, where it has none. Other text is followed by it.
    fn with_key(&self, step: &Step, text: &str) -> String {
        if !step.kind.keyed || step.kind.reads || self.is_spent(step) {
            return text.to_owned();
        }
        let object = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(text);
        match object {
            Ok(mut fields) if !fields.contains_key("key") => {
                fields.insert("key".into(), json!(step.key()));
                serde_json::Value::Object(fields).to_string()
            }
            _ => format!("{text} key: {}", step.key()),
        }
    }

    fn key_of(&self, step: &Step) -> String {
        match step.kind.keyed && !step.kind.reads && !self.is_spent(step) {
            true => format!(" key: {}", step.key()),
            false => String::new(),
        }
    }

    /// Why a read may be out of date.
    pub(super) fn changed_since(&self, read: &Step) -> Option<String> {
        let began = read.began.filter(|_| read.kind.reads)?;
        let changes = self
            .steps
            .values()
            .rev()
            .filter(|step| step.acts() && step.began.is_some());
        let mut later = changes.filter(|step| step.ended.is_none_or(|ended| ended >= began));
        let change = later.next()?;
        let change = match &change.phase {
            Phase::Ended(End::Done(_)) => format!("{} was done since", name(change)),
            Phase::Ended(_) => format!("it is unknown whether {} was done since", name(change)),
            _ => format!("{} is still running", name(change)),
        };
        Some(format!(
            "This may be out of date: {change}. Look again if it matters."
        ))
    }

    /// The last change like `step` before it. Should `step` be one too many, or that one's end
    /// be lost, this is how the model can notice.
    fn earlier(&self, step: &Step) -> String {
        let mut earlier = self.steps.range(..step.id).rev().map(|(_, first)| first);
        let first = earlier.find(|first| {
            let alike = first.is_like(step) || step.unseen.contains(&first.id);
            !step.kind.reads
                && first.tool == step.tool
                && alike
                && first.acts()
                && first.began.is_some()
        });
        // One whose own answer goes out with this says it there.
        let alone = |first: &&Step| first.slot.is_none() || !first.is_ended();
        let first = first.filter(|_| !step.tool.is_empty()).filter(alone);
        let Some(first) = first else {
            return String::new();
        };
        let (called, as_well) = (name(first), matches!(step.end(), Some(End::Done(_))));
        match first.end() {
            Some(End::Done(result)) if as_well => {
                format!(" Asked for before it, {called} was done as well: {result}")
            }
            Some(End::Done(result)) => format!(" An earlier call, {called}, was done: {result}"),
            Some(End::Unknown(why)) => {
                format!(" It is unknown whether an earlier call, {called}, was done. {why}")
            }
            _ => format!(" An earlier call, {called}, is still running."),
        }
    }

    /// Why `step` was not run, and what became of the first. The sentences are those that
    /// worked best in real calls.
    fn refusal(&self, step: &Step) -> String {
        let this = format!("This call {} did nothing new: it was not run.", name(step));
        let first = step
            .repeats
            .iter()
            .rev()
            .filter_map(|id| self.steps.get(id));
        let first = first
            .clone()
            .find(|first| first.acts())
            .or(first.clone().next());
        let Some(first) = first else { return this };
        let called = name(first);
        let done = self.done_so_far(step);
        // The latest of the action is what one more would follow.
        let latest = self.latest(step).filter(|latest| !self.is_spent(latest));
        let unknown = matches!(first.end(), Some(End::Unknown(_)));
        let again = match (step.kind.keyed, latest) {
            _ if first.overdue => " It still runs, and what comes of it will follow.".into(),
            // It may have been done: another is no answer to that.
            (true, Some(latest)) if unknown && !step.quoted_spent => format!(
                " Tell the person that this is not known, and let somebody check. Only if they \
                 checked and want one more, call again with {AFTER} set to this key: {}.",
                latest.key()
            ),
            (false, _) if unknown => " Tell the person that this is not known, and let somebody \
                                      check before it is asked for again."
                .into(),
            (true, Some(latest)) if !step.quoted_spent => format!(
                " Tell the person only that. If the person asked for one more, call again now \
                 with {AFTER} set to this key: {}, and say that it is done only after that call \
                 returns done.",
                latest.key()
            ),
            (true, _) => " Nothing is left to do unless the person asks for yet another.".into(),
            (false, _) => " If the person wants one more, call it again.".into(),
        };
        let first = match first.end() {
            Some(End::Done(result)) => {
                format!("Done so far: {done}, by an earlier call, {called}: {result}")
            }
            Some(End::Unknown(why)) => {
                format!("It is unknown whether an earlier call, {called}, was done. {why}")
            }
            Some(End::NotRun(why)) => {
                format!("An earlier call, {called}, was not done either. {why}")
            }
            None => format!("An earlier call, {called}, is not finished."),
        };
        format!("{this} {first}{again}")
    }

    fn done_so_far(&self, step: &Step) -> usize {
        let equal = |first: &&Step| first.is_like(step);
        let steps = self.steps.values().filter(equal);
        steps
            .filter(|first| matches!(first.end(), Some(End::Done(_))))
            .count()
    }

    /// The latest step of the action of `step` that did or may do something.
    pub(super) fn latest(&self, step: &Step) -> Option<&Step> {
        let mut equal = self.steps.values().rev();
        equal.find(|first| first.is_like(step) && first.acts())
    }

    /// Whether the key of `step` was used, by a call that did not come to nothing.
    fn is_spent(&self, step: &Step) -> bool {
        let by = step.used_by.and_then(|id| self.steps.get(&id));
        by.is_some_and(Step::acts)
    }

    /// What `step` quoted, against the keys of its action.
    pub(super) fn quote(&self, step: &Step, quotes: Option<&str>) -> (Quote, Option<u64>) {
        if !step.kind.keyed {
            return (Quote::Unasked, None);
        }
        let equal = |first: &&Step| first.is_like(step);
        let of = |key: &str| {
            self.steps
                .values()
                .filter(equal)
                .find(|first| first.key() == key)
        };
        let Some(first) = quotes.and_then(of) else {
            return (Quote::Nothing, None);
        };
        let latest = self.latest(step);
        // Its key went out while its end was unknown, and it came to nothing. Nothing was done
        // since, so the key says as much as that of the call before it.
        if first.came_to_nothing()
            && first.key_on == Some(self.link.number)
            && latest.is_none_or(|latest| latest.id < first.id)
        {
            return (Quote::Fresh, latest.map(|latest| latest.id));
        }
        let latest = latest.is_some_and(|latest| latest.id == first.id);
        // Equal calls of one breath are all wanted, also where they quote one key.
        let by = first.used_by.and_then(|id| self.steps.get(&id));
        if by.is_some_and(|by| by.is_together_with(step)) {
            return (Quote::Fresh, None);
        }
        match (
            self.is_spent(first),
            latest && first.is_ended() && first.key_on == Some(self.link.number),
        ) {
            (true, _) => (Quote::Spent, None),
            (false, true) => (Quote::Fresh, Some(first.id)),
            _ => (Quote::Nothing, None),
        }
    }
}
