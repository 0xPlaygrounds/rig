//! The `/model`, `/effort` and `/cache` pickers, which any front that shows
//! pickers shows.

use rig_harness::prelude::*;
use rig_harness::rig_core::catalog::{Connector, ModelSpec, ModelStatus};

use super::ModelItem;

/// The same plugin choices in the picker and the editor.
pub(super) fn contributions<'a>(items: impl Iterator<Item = &'a ModelItem>) -> Vec<&'a ModelItem> {
    let mut items: Vec<_> = items.collect();
    items.sort_by(|a, b| a.name.cmp(&b.name));
    items
}

/// List usable and pending models in catalog order. Only the picker also
/// names a current model it cannot use, first and with the reason.
pub(super) fn catalog<'a>(
    models: &'a Connector,
    current: Option<&ModelChoice>,
) -> Vec<(&'a ModelSpec, String)> {
    let identity = |spec: &'a ModelSpec| (spec.provider.vendor(), spec.id.as_str());
    let current = current
        .and_then(|choice| models.catalog().resolve(&choice.0).ok())
        .map(|found| identity(found.spec));
    let mut listed = Vec::new();
    for (spec, status) in models.statuses() {
        let available = matches!(status, ModelStatus::Usable | ModelStatus::Checking);
        let note = match status {
            ModelStatus::Usable => match models.plan(spec) {
                Some(plan) => format!("  ({plan} plan)"),
                None if spec.provider.requires_credential() => String::new(),
                None => "  (no key needed)".to_owned(),
            },
            ModelStatus::Checking => "  (checking your plan)".to_owned(),
            _ if current != Some(identity(spec)) => continue,
            ModelStatus::NoKey(tried) => format!("  (no key: set {})", tried.join(" or ")),
            ModelStatus::Unconfigured => "  (at its default address)".to_owned(),
            ModelStatus::NoTools => "  (calls no tools)".to_owned(),
            ModelStatus::Unavailable(why) | ModelStatus::NotOffered(why) => {
                format!("  (unavailable: {why})")
            }
        };
        if available {
            listed.push((spec, note));
        } else {
            listed.insert(0, (spec, note));
        }
    }
    listed
}

/// The `/model` picker, whose lines follow the catalog's models.
#[derive(Component)]
pub(super) struct ModelList;

/// The [`ModelItem`]s, then the catalog's models that can be used, after
/// the agent's `current` model when it is not one of them, such as one
/// whose key is gone; the current one says so. Returns the lines and the
/// one to select at first, or tells the agent why there is no choice.
pub(super) fn model_items(
    models: &Models,
    contributed: &Query<&ModelItem>,
    agent: Option<Entity>,
    chosen: &Query<&ModelChoice>,
    notices: &mut MessageWriter<Notice>,
) -> Option<(Vec<PickItem>, usize)> {
    let current = agent.and_then(|agent| chosen.get(agent).ok());
    let contributed = contributions(contributed.iter())
        .into_iter()
        .map(|item| PickItem::new(item.label.clone(), item.command.clone()));
    let listed = catalog(&models.0, current).into_iter().map(|(spec, note)| {
        let reference = spec.reference();
        PickItem::new(
            format!("{reference}  {}{note}", spec.display_name),
            format!("model {reference}"),
        )
    });
    let current = current.map(|current| format!("model {}", current.0));
    let mut items: Vec<PickItem> = contributed.chain(listed).collect();
    if items.is_empty() {
        if let Some(agent) = agent {
            notices.write(Notice::error(agent, nothing_usable(models)));
        }
        return None;
    }
    let at = current.and_then(|command| items.iter().position(|item| item.command == command));
    if let Some(item) = at.and_then(|at| items.get_mut(at)) {
        item.detail = Some("current".to_owned());
    }
    Some((items, at.unwrap_or(0)))
}

/// Why no model can be used, when an unreadable saved key file or a
/// sign-in's own refusal explains it.
pub(super) fn unusable_reason(models: &Models) -> Option<String> {
    unusable_reason_in(models, &models.0.statuses())
}

/// Same as [`unusable_reason`], reusing precomputed `statuses`.
pub(super) fn unusable_reason_in(
    models: &Models,
    statuses: &[(&ModelSpec, ModelStatus)],
) -> Option<String> {
    let unreadable =
        (statuses.iter()).find_map(|(_, status)| crate::login::keys::unreadable_key(status));
    // Why a sign-in's models cannot be used: it could not ask its
    // account, else the account offers none of them.
    let signed_in = || {
        statuses
            .iter()
            .filter(|(spec, _)| models.0.plan(spec).is_some())
    };
    let unasked = signed_in().find_map(|(_, status)| match status {
        ModelStatus::Unavailable(why) => Some(why.clone()),
        _ => None,
    });
    unreadable.or(unasked).or_else(|| {
        signed_in().find_map(|(_, status)| match status {
            ModelStatus::NotOffered(why) => Some(why.clone()),
            _ => None,
        })
    })
}

/// Why no model can be used, and how to make one usable: an unreadable key
/// file's or a sign-in's own reason, when its models are why.
pub(super) fn nothing_usable(models: &Models) -> String {
    let why = unusable_reason(models).unwrap_or_else(|| {
        "export a provider's API key, such as OPENAI_API_KEY, sign in with /login, or name a \
         local server with OLLAMA_API_BASE_URL"
            .to_owned()
    });
    format!("No model can be used now: {why}.")
}

/// Keeps the lines of an open `/model` picker current once the [`Models`]
/// changed, such as when a sign-in learned which models its account
/// offers, before the terminal view finds its selection again; closes one
/// left with no line, saying why, as opening it would have.
pub(super) fn relist(
    models: Res<Models>,
    contributed: Query<&ModelItem>,
    chosen: Query<&ModelChoice>,
    mut lists: Query<(Entity, &mut Picker), With<ModelList>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    if !models.is_changed() {
        return;
    }
    for (list, mut picker) in &mut lists {
        let Some((items, selected)) =
            model_items(&models, &contributed, picker.agent, &chosen, &mut notices)
        else {
            commands.entity(list).despawn();
            continue;
        };
        if picker.items != items {
            // Read only by a picker not shown yet, such as one queued behind
            // another; a shown one keeps its own selection.
            picker.items = items;
            picker.selected = selected;
        }
    }
}

/// A [`ModelSetting`] the user picks with a command of its own.
pub(super) trait PickSetting: ModelSetting {
    /// The settings `spec` takes, each running the command that sets it.
    fn picker(spec: &ModelSpec, subagent: bool) -> Picker;
}

impl PickSetting for ReasoningSetting {
    fn picker(spec: &ModelSpec, _: bool) -> Picker {
        let choices = spec.reasoning.choices().into_iter();
        Picker {
            items: choices
                .map(|choice| PickItem::new(choice.label(), format!("effort {}", choice.name)))
                .collect(),
            ..Picker::new(format!("Reasoning for {}", spec.display_name))
        }
    }
}

impl PickSetting for FastSetting {
    fn picker(spec: &ModelSpec, _: bool) -> Picker {
        Picker {
            items: vec![
                PickItem::new("on: faster, at a higher price", "fast on"),
                PickItem::new("off", "fast off"),
            ],
            ..Picker::new(format!("Fast mode for {}", spec.display_name))
        }
    }
}

impl PickSetting for CacheSetting {
    fn picker(spec: &ModelSpec, subagent: bool) -> Picker {
        let item = |choice| {
            let command = format!("cache {}", spec.cache_name_of(choice));
            PickItem::new(spec.cache_label_of(choice, subagent), command)
        };
        Picker {
            items: spec.cache_choices().into_iter().map(item).collect(),
            ..Picker::new(format!("Cache retention for {}", spec.display_name))
        }
    }
}
