//! Only inactive drafts and scroll anchors live here. The editor and pane own the live ones.
use super::*;
use crate::MainPane;
use crate::transcript::Scroll;
use std::collections::HashMap;

const FILE: &str = "tui/positions.json";

#[derive(Default, Serialize, Deserialize)]
struct Position {
    text: String,
    cursor: usize,
    scroll: Scroll,
    #[serde(skip)]
    completion: CompletionState,
    #[serde(skip)]
    refused: Option<String>,
}

/// Initialize this resource to keep an independent main editor and scroll position
/// for each agent in this terminal, including across reload and session resume.
#[derive(Resource, Default, Serialize, Deserialize)]
pub struct AgentPositions {
    // Which agent owns the editor, even between despawn and fallback selection.
    owner: Option<AgentId>,
    parked: HashMap<AgentId, Position>,
}

impl AgentPositions {
    /// Whether closing this agent would discard unsent text. The live editor
    /// owns the current draft; history previews and question answers aren't drafts.
    pub fn has_draft(&self, id: &AgentId, editor: Option<&Editor>) -> bool {
        if self.owner.as_ref() == Some(id) {
            editor.is_some_and(|input| !input.unsent().is_empty())
        } else {
            self.parked
                .get(id)
                .is_some_and(|position| !position.text.is_empty())
        }
    }

    /// Release the parked view of a retired agent after moving focus away.
    pub fn forget(&mut self, id: &AgentId) {
        self.parked.remove(id);
    }

    pub(super) fn switch(
        &mut self,
        id: AgentId,
        input: &mut Editor,
        pane: Option<&mut PaneState>,
        view: &mut TuiView,
    ) {
        if self.owner.as_ref() == Some(&id) {
            return;
        }
        let next = self.parked.remove(&id).unwrap_or_default();
        view.completion.close();
        let old = Position {
            text: input.unsent().to_owned(),
            cursor: input.cursor(),
            scroll: pane
                .map(|pane| std::mem::replace(&mut pane.scroll, next.scroll))
                .unwrap_or_default(),
            completion: std::mem::replace(&mut view.completion, next.completion),
            refused: std::mem::replace(&mut view.refused, next.refused),
        };
        if let Some(owner) = self.owner.replace(id) {
            self.parked.insert(owner, old);
        }
        input.replace_draft(next.text, next.cursor);
        view.selection = None;
        view.pasted = false;
    }
}

/// The harness also selects directly at startup and after a despawn, without ShowAgent.
pub(crate) fn sync_position(
    shown: Res<ShownAgent>,
    agents: Query<&AgentId, With<Agent>>,
    mut positions: ResMut<AgentPositions>,
    mut view: ResMut<TuiView>,
    mut input: Query<&mut Editor, With<MainEditor>>,
    mut panes: Query<&mut PaneState, With<MainPane>>,
) {
    let Some(id) = shown.0.and_then(|entity| agents.get(entity).ok()) else {
        return;
    };
    if positions.owner.as_ref() == Some(id) {
        return;
    }
    if let Ok(mut input) = input.single_mut() {
        if positions.owner.is_none() && !positions.parked.contains_key(id) {
            positions.owner = Some(id.clone());
            return;
        }
        positions.switch(
            id.clone(),
            &mut input,
            panes.single_mut().ok().as_deref_mut(),
            &mut view,
        );
    }
}

/// Persist the person's draft, never the answer to a pending question or a history preview.
pub(crate) fn keep_draft(
    data: Option<Res<PluginData>>,
    mut positions: ResMut<AgentPositions>,
    input: Query<&Editor, With<MainEditor>>,
    panes: Query<&PaneState, With<MainPane>>,
) {
    let (Some(data), Some(owner), Ok(input)) = (data, positions.owner.clone(), input.single())
    else {
        return;
    };
    positions.parked.insert(
        owner.clone(),
        Position {
            text: input.unsent().to_owned(),
            cursor: input.cursor(),
            scroll: panes
                .single()
                .map(|pane| pane.scroll.clone())
                .unwrap_or_default(),
            ..Default::default()
        },
    );
    let encoded = serde_json::to_vec(&*positions);
    positions.parked.remove(&owner);
    match encoded {
        Ok(bytes) => {
            if let Err(error) = data.session.write_file(FILE, &bytes) {
                warn!("could not save terminal positions: {error}");
            }
        }
        Err(error) => warn!("could not encode terminal positions: {error}"),
    }
}

pub(crate) fn load_draft(
    data: Option<Res<PluginData>>,
    mut positions: ResMut<AgentPositions>,
    agents: Query<(Entity, &AgentId), With<Agent>>,
    mut shown: ResMut<ShownAgent>,
    mut view: ResMut<TuiView>,
    mut input: Query<&mut Editor, With<MainEditor>>,
    mut panes: Query<&mut PaneState, With<MainPane>>,
) {
    let Some(data) = data else { return };
    let Ok(bytes) = data.session.read_file(FILE) else {
        return;
    };
    let Ok(mut saved) = serde_json::from_slice::<AgentPositions>(&bytes) else {
        warn!("could not read terminal positions");
        return;
    };
    let owner = saved.owner.take();
    *positions = saved;
    if let Some((entity, id)) = agents.iter().find(|(_, id)| Some(*id) == owner.as_ref())
        && let Ok(mut input) = input.single_mut()
    {
        shown.0 = Some(entity);
        positions.switch(
            id.clone(),
            &mut input,
            panes.single_mut().ok().as_deref_mut(),
            &mut view,
        );
    }
    data.session.remove_file(FILE).ok();
}
