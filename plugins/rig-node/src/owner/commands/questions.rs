//! Show a question and take an answer only while the same effect is open.
use super::*;
use rig_harness::ask::{Answer, Ask};

#[derive(Resource)]
struct Run(uuid::Uuid);

pub(super) fn install(app: &mut App) {
    // Effect numbers can start again after a reload of the same session.
    app.insert_resource(Run(uuid::Uuid::new_v4()));
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Page {
    tool_approvals: bool,
}

struct Open {
    entity: Entity,
    id: String,
    ask: Ask,
    allowed: bool,
}

fn open(world: &mut World, agent: Entity) -> Option<Open> {
    let mut asks = world.query_filtered::<(
        Entity,
        &Effect,
        &Ask,
        Option<&ForAgent>,
        &Decision,
        Has<HoldOf>,
    ), (Without<Outcome>, Without<Settled>, Without<SupersededBy>)>();
    let (entity, effect, ask, _, _, holds) = asks
        .iter(world)
        .filter(|(_, _, _, owner, decision, _)| {
            owner.is_none_or(|to| to.0 == agent) && !decision.is_decided()
        })
        .min_by_key(|(_, effect, ..)| effect.id())?;
    // Approvals, including those from external plugins, hold their call. This
    // permission is deliberately not in the editable settings catalogue.
    let allowed = !holds
        || Settings::read(&RigHome::of(world).settings())
            .get::<Page>("page")
            .is_ok_and(|page| page.tool_approvals);
    Some(Open {
        entity,
        id: format!("{}:{}", world.resource::<Run>().0, effect.id()),
        ask: ask.clone(),
        allowed,
    })
}

pub(super) fn number(world: &mut World, agent: Entity) -> Option<u64> {
    let question = open(world, agent)?;
    Some(world.get::<Effect>(question.entity)?.id().as_u64())
}

pub(super) fn show(world: &mut World, agent: Entity) -> Reply {
    let question = open(world, agent).map(
        |Open {
             id, ask, allowed, ..
         }| {
            json!({
                "id": id, "title": ask.title, "text": ask.body, "choices": ask.choices,
                "free": ask.free_text, "multiple": ask.multiple, "inline": ask.inline,
                "multiline": ask.multiline, "initial": ask.initial, "allowed": allowed,
            })
        },
    );
    Reply::Command(json!({"ok":{"question":question}}))
}

pub(super) fn answer(
    world: &mut World,
    agent: Entity,
    id: &str,
    choices: &[String],
    text: Option<&str>,
) -> Reply {
    let Some(Open {
        entity,
        ask,
        allowed,
        ..
    }) = open(world, agent).filter(|q| q.id == id)
    else {
        return Reply::Rejected(Reject::Stale);
    };
    if !allowed {
        return Reply::Rejected(Reject::Denied);
    }
    let ordered = ask
        .choices
        .iter()
        .filter(|item| choices.contains(&item.id))
        .map(|item| item.id.clone())
        .collect::<Vec<_>>();
    if ordered.len() != choices.len() || text.is_some() && !ask.free_text {
        return invalid("Choose an answer from this question.");
    }
    let answer = Answer {
        choices: ordered,
        text: text.map(str::to_owned),
    };
    if let Err(why) = ask.check(&answer) {
        return invalid(&why.to_string());
    }
    if world
        .get_mut::<Decision>(entity)
        .is_some_and(|mut decision| decision.decide(Decider::Person, answer.outcome()))
    {
        Reply::Command(json!({"ok":{}}))
    } else {
        Reply::Rejected(Reject::Stale)
    }
}
