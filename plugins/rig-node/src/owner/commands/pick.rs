//! Show plugin choices without transferring the commands behind their labels.
use super::*;
use rig_harness::pick::Ticked;
use uuid::Uuid;

/// A choice belongs to this exact list in this run, not just its position.
#[derive(Component)]
struct Issued {
    id: String,
    revision: String,
    list: Picker,
}

fn current(world: &mut World, agent: Entity) -> Option<Entity> {
    let shown = world.get_resource::<ShownAgent>().and_then(|shown| shown.0);
    let mut lists = world.query_filtered::<(Entity, &Picker), (Without<Ask>, Without<HoldOf>)>();
    lists
        .iter(world)
        .filter(|(_, p)| p.agent.or(shown) == Some(agent))
        .map(|(entity, _)| entity)
        .last()
}

pub(super) fn show(world: &mut World, agent: Entity) -> Reply {
    let Some(entity) = current(world, agent) else {
        return Reply::Command(json!({"ok":{"picker":null}}));
    };
    let Some(list) = world.get::<Picker>(entity) else {
        return Reply::Rejected(Reject::Stale);
    };
    let issued = world.get::<Issued>(entity);
    if issued.is_none_or(|old| old.list != *list) {
        let next = Issued {
            id: issued.map_or_else(|| Uuid::new_v4().to_string(), |old| old.id.clone()),
            revision: Uuid::new_v4().to_string(),
            list: list.clone(),
        };
        world.entity_mut(entity).insert(next);
    }
    let Some(issued) = world.get::<Issued>(entity) else {
        return Reply::Rejected(Reject::Stale);
    };
    let p = &issued.list;
    let items: Vec<_> = p
        .items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let detail: Vec<_> = item.detail.iter().map(|d| ["", d.as_str()]).collect();
            json!({"id":i.to_string(),"label":item.label,"detail":detail,"more":item.more,
            "parent":item.parent.map(|at|at.to_string()),"checked":item.checked})
        })
        .collect();
    let selected = p.items.get(p.selected).map(|_| p.selected.to_string());
    Reply::Command(json!({"ok":{"picker":{
        "id":issued.id,"revision":issued.revision,"title":p.title,"body":p.body,
        "items":items,"selected":selected,"multiple":p.multiple,"open_all":p.open_all,
        "free_text":p.free_text,"secret":p.secret
    }}}))
}

pub(super) fn answer(
    world: &mut World,
    agent: Entity,
    id: &str,
    revision: &str,
    choice: Option<(&[String], Option<&str>)>,
) -> Reply {
    let Some(entity) = current(world, agent) else {
        return Reply::Rejected(Reject::Stale);
    };
    let Some(issued) = world.get::<Issued>(entity).filter(|old| {
        old.id == id && old.revision == revision && world.get::<Picker>(entity) == Some(&old.list)
    }) else {
        return Reply::Rejected(Reject::Stale);
    };
    let mut switch = None;
    let chosen = if let Some((items, text)) = choice {
        let p = &issued.list;
        if (!p.free_text && text.is_some())
            || (!p.multiple && items.len() > 1)
            || (!p.multiple && items.is_empty() && text.is_none())
        {
            return invalid("This picker does not take that answer.");
        }
        let Some(mut positions) = items
            .iter()
            .map(|id| {
                id.parse::<usize>()
                    .ok()
                    .filter(|i| *i < p.items.len() && i.to_string() == *id)
            })
            .collect::<Option<Vec<_>>>()
        else {
            return invalid("No such item.");
        };
        positions.sort_unstable();
        positions.dedup();
        if p.multiple {
            world.entity_mut(entity).insert(Ticked(positions.clone()));
        } else if let [index] = positions.as_slice() {
            switch = p
                .items
                .get(*index)
                .and_then(|item| item.command.strip_prefix("agents "))
                .map(str::to_owned);
        }
        Some(Chosen {
            items: positions,
            text: text.map(str::to_owned),
        })
    } else {
        None
    };
    world.trigger(Pick::person(entity, chosen));
    world.flush();
    // A terminal selection cannot move the independent window by itself.
    if let Some(id) = switch
        && let Some(shown) = world.get_resource::<ShownAgent>().and_then(|shown| shown.0)
        && world
            .get::<AgentId>(shown)
            .is_some_and(|agent| agent.0 == id)
    {
        return Reply::Command(json!({"ok":{"show":id}}));
    }
    Reply::Command(json!({"ok":{}}))
}
