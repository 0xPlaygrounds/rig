//! The owner's open lists as local pickers. The list, its texts and its
//! preview are the owner's; where the user is in it (the highlighted item,
//! the ticks, what is typed) is this client's, kept across the owner's
//! revisions of the same list and told to the owner as it changes
//! ([`Request::Look`]), so the plugin that opened the list previews and
//! counts as it does for a front on its own machine.

use std::collections::HashMap;

use rig_harness::pick::{Highlighted, PickItem, PickPreview, Picker, Ticked};
use rig_harness::prelude::*;
use rig_mux::wire::{ChoiceList, Request};
use rig_tui::crossterm::event::KeyCode;
use rig_tui::{ChoiceAction, ChoiceKeys};
use uuid::Uuid;

use super::{RemoteChoice, Tab, Workspace};

/// The owner's revision of the list a local picker shows.
#[derive(Component)]
struct Seen(u64);

/// What the owner was last told of a local picker: the item highlighted
/// and the items ticked. `None` until the view showed the picker.
#[derive(Component, Default)]
struct Looked(Option<(Option<usize>, Vec<usize>)>);

/// Tells the owner where the user is in its lists.
pub(super) fn install(app: &mut App) {
    // A second key may close the picker or switch tabs in this frame.
    app.add_systems(
        rig_tui::TuiKeys,
        look.after(rig_tui::InputSystems::Dispatch),
    )
    .add_systems(Last, look);
}

/// The items of `list`, ticked as `ticked` says when the user's ticks are
/// known, else as the owner sent them.
fn items(list: &ChoiceList, ticked: Option<&[usize]>) -> Vec<PickItem> {
    (list.items.iter().enumerate())
        .map(|(index, item)| PickItem {
            label: item.label.clone(),
            detail: item.detail.clone(),
            more: item.more.clone(),
            checked: ticked.map_or(item.checked, |ticked| ticked.contains(&index)),
            parent: item.parent,
            command: String::new(),
        })
        .collect()
}

/// Makes the local pickers of `entity`'s agent those `tab`'s owner offers:
/// a list gone is despawned, a new one spawned, and one the owner revised
/// keeps its picker, and the user's place in it, with the new texts.
pub(super) fn sync(
    world: &mut World,
    entity: Entity,
    tab: &Tab,
    options: &mut HashMap<Uuid, Entity>,
) {
    options.retain(|token, local| {
        if world.get::<RemoteChoice>(*local).is_some()
            && tab.state.choices.iter().any(|list| list.token == *token)
        {
            return true;
        }
        let _ = world.try_despawn(*local);
        false
    });
    for list in &tab.state.choices {
        if tab.answering.values().any(|token| *token == list.token) {
            continue;
        }
        match options.get(&list.token) {
            Some(local) => revise(world, *local, list),
            None => {
                options.insert(list.token, spawn(world, entity, list));
            }
        }
    }
}

fn spawn(world: &mut World, agent: Entity, list: &ChoiceList) -> Entity {
    if let Some(question) = &list.question {
        let mut ask = Ask::new(&list.title).body(&list.body);
        ask.free_text = list.free_text;
        ask.multiple = list.multiple;
        ask.inline = question.inline;
        ask.initial.clone_from(&question.initial);
        ask.multiline = question.multiline;
        ask.choices = list
            .items
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let mut choice = Choice::new(index.to_string(), &item.label);
                choice.checked = item.checked;
                choice.more.clone_from(&item.more);
                choice
            })
            .collect();
        return world
            .spawn((
                rig_tui::AttachedQuestion(ask),
                RemoteChoice(list.token),
                Seen(list.revision),
            ))
            .id();
    }
    let mut picker = Picker::new(&list.title).body(&list.body).for_agent(agent);
    picker.open_all = list.open_all;
    picker.selected = list.selected;
    picker.free_text = list.free_text;
    picker.secret = list.secret;
    picker.multiple = list.multiple;
    picker.items = items(list, None);
    let mut local = world.spawn((
        picker,
        RemoteChoice(list.token),
        Seen(list.revision),
        Looked::default(),
    ));
    if let Some(preview) = &list.preview {
        local.insert(PickPreview::Text(preview.clone()));
    }
    if list.enter_ticks {
        // As the list's plugin tells the terminal view on its own machine.
        local.insert(ChoiceKeys(vec![(KeyCode::Enter, ChoiceAction::Tick)]));
    }
    local.id()
}

/// Takes the owner's new texts into the picker `local`, leaving alone the
/// user's selection and ticks, which the owner's echo lags behind.
fn revise(world: &mut World, local: Entity, list: &ChoiceList) {
    let Ok(mut local) = world.get_entity_mut(local) else {
        return;
    };
    if local
        .get::<Seen>()
        .is_some_and(|seen| seen.0 == list.revision)
    {
        return;
    }
    local.insert(Seen(list.revision));
    if let Some(mut question) = local.get_mut::<rig_tui::AttachedQuestion>() {
        question.0.body.clone_from(&list.body);
        for (choice, item) in question.0.choices.iter_mut().zip(&list.items) {
            choice.more.clone_from(&item.more);
        }
        return;
    }
    let ticked = (local.get::<Ticked>())
        .filter(|_| list.multiple)
        .map(|ticked| ticked.0.clone());
    let items = items(list, ticked.as_deref());
    // Written only when it differs: the view fills a changed picker again.
    let same = local.get::<Picker>().is_some_and(|picker| {
        picker.body == list.body
            && picker.items.len() == items.len()
            && (picker.items.iter().zip(&items)).all(|(a, b)| {
                a.label == b.label
                    && a.detail == b.detail
                    && a.more == b.more
                    && a.checked == b.checked
                    && a.parent == b.parent
            })
    });
    if !same && let Some(mut picker) = local.get_mut::<Picker>() {
        picker.body.clone_from(&list.body);
        picker.items = items;
    }
    match &list.preview {
        Some(text) => {
            let preview = PickPreview::Text(text.clone());
            if local.get::<PickPreview>() != Some(&preview) {
                local.insert(preview);
            }
        }
        None => {
            local.remove::<PickPreview>();
        }
    }
}

/// Tells the owner the highlighted item and the ticks of each of its lists
/// when they changed, once the view set them: a picker not shown yet says
/// nothing, so the owner's own ticks stay.
fn look(
    mut workspace: ResMut<Workspace>,
    mut choices: Query<(
        Entity,
        &RemoteChoice,
        &Picker,
        Option<&Highlighted>,
        &rig_tui::PickerInput,
        &mut Looked,
    )>,
) {
    for (entity, choice, picker, highlighted, input, mut looked) in &mut choices {
        if workspace.options.get(&choice.0) != Some(&entity) {
            continue;
        }
        let view = (highlighted.map(|h| h.0), input.ticks().to_vec());
        let ticks_changed = picker.multiple
            && match &looked.0 {
                Some((_, last)) => last != &view.1,
                None => picker
                    .items
                    .iter()
                    .enumerate()
                    .filter_map(|(i, item)| item.checked.then_some(i))
                    .ne(view.1.iter().copied()),
            };
        if looked.0.is_none() && highlighted.is_none() && !ticks_changed {
            continue;
        }
        if looked.0.as_ref() == Some(&view) {
            continue;
        }
        let Some(tab) = workspace.current() else {
            continue;
        };
        let (Some(runtime), Some(link)) = (tab.runtime, tab.link.as_ref()) else {
            continue;
        };
        let request = Request::Look {
            runtime,
            token: choice.0,
            highlighted: view.0,
            ticked: ticks_changed.then(|| view.1.clone()),
        };
        // A full queue is tried again next frame: the view is unchanged.
        if link.submit.try_send(request).is_ok() {
            looked.0 = Some(view);
        }
    }
}
