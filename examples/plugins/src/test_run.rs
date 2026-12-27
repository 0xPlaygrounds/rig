//! What the plugins' tests share: an agent answered by a scripted model.

use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::prelude::*;
use rig_harness_test_support::{
    Ended, MemoryStore, ToolOutputs, app_on, connect, first_agent, log_ended, log_tool_outputs, say,
};

/// The kernel on a session store with a plugin added, and its one agent.
pub(crate) struct Run {
    pub(crate) app: App,
    pub(crate) wakes: Receiver<()>,
    pub(crate) agent: Entity,
}

impl Run {
    /// The session in `store`, restored, with `settings` as the user's
    /// `settings.toml`, what `add` adds, and `model` answering the agent.
    pub(crate) fn new(
        store: &MemoryStore,
        settings: &str,
        model: &Model<MockScript, MockRuntime>,
        add: impl FnOnce(&mut App),
    ) -> Self {
        let (mut app, wakes) = app_on(store);
        app.insert_resource(Settings::from_toml(settings))
            .add_plugins((AgentPlugin, SessionLogPlugin))
            .init_resource::<Ended>()
            .add_observer(log_ended)
            .init_resource::<ToolOutputs>()
            .add_observer(log_tool_outputs);
        add(&mut app);
        app.finish();
        app.cleanup();
        app.update();
        let agent = first_agent(app.world_mut()).unwrap_or(Entity::PLACEHOLDER);
        if let Some(connection) = connect(model) {
            app.world_mut().entity_mut(agent).insert(connection);
        }
        Self { app, wakes, agent }
    }

    /// Sends the agent `text` and runs its turn to the end.
    pub(crate) fn say(&mut self, text: &str) {
        say(&mut self.app, &self.wakes, self.agent, text);
    }

    /// What the model read as the result of its call `id`.
    pub(crate) fn output(&self, id: &str) -> String {
        let outputs = self.app.world().resource::<ToolOutputs>();
        outputs.0.get(id).cloned().unwrap_or_default()
    }
}
