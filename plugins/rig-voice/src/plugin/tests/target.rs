//! What the integrated voice does when only the agent it looks up changes:
//! the traces of `rig-node-companion`, with the faults they find in it.
use super::*;
use rig_node_companion::traces::{ALL, Stage as Companion, Step, play};

/// A session whose voice has been with each of `lines` in turn. An old line
/// can still try to tell.
struct Integrated {
    app: App,
    wakes: Receiver<()>,
    agents: Vec<(Entity, AgentId)>,
    lines: Vec<(Sender<Up>, Receiver<Down>, usize)>,
}

impl Integrated {
    fn new() -> Result<Self, String> {
        let (mut app, wakes) = open(&MemoryStore::default(), true, true);
        let world = app.world_mut();
        let first = roster::resolve(world, Some(1))?;
        let second = create(world, "other", 2)?;
        let agents = [first, second]
            .into_iter()
            .filter_map(|agent| Some((agent, world.get::<AgentId>(agent)?.clone())))
            .collect();
        multiplexer::select(world, 1);
        app.update();
        Ok(Self {
            app,
            wakes,
            agents,
            lines: Vec::new(),
        })
    }

    fn agent(&self, number: usize) -> (Entity, AgentId) {
        let agent = self.agents.get(number.wrapping_sub(1)).cloned();
        agent.unwrap_or_else(|| (Entity::PLACEHOLDER, ORCHESTRATOR_ID.clone()))
    }
}

impl Companion for Integrated {
    fn act(&mut self, step: Step<'_>) {
        match step {
            Step::Display(number) => {
                multiplexer::select(self.app.world_mut(), number);
            }
            Step::Target(number) => {
                let (_, id) = self.agent(number);
                let world = self.app.world_mut();
                retarget(world, id);
                let selected = roster::selected(world);
                let (handle, ups, downs) = Handle::channels();
                let mut live = world.resource_mut::<Live>();
                live.session = Some((Provider::OpenAi, Mutex::new(handle)));
                live.phase = Phase::Listening;
                live.announced = selected;
                self.lines.push((ups, downs, 0));
            }
            Step::Heard { context, text } => {
                if let Some((ups, ..)) = self.lines.get(context.wrapping_sub(1)) {
                    // A line that was hung up takes nothing.
                    let _ = ups.send(Up::Heard(text.to_owned()));
                }
            }
            Step::Busy(number) => {
                let (agent, _) = self.agent(number);
                self.app.add_systems(
                    AgentPass,
                    rig_harness_test_support::hold_turn_calls.in_set(Stage::Gate),
                );
                let world = self.app.world_mut();
                // Its own model takes the work, not the line.
                world.resource_mut::<Live>().phase = Phase::Connecting;
                world.trigger(Deliver::new(agent, "some work", DeliveryMode::Steer));
                self.app.update();
                let world = self.app.world_mut();
                world.resource_mut::<Live>().phase = Phase::Listening;
                assert!(world.get::<ActiveTurn>(agent).is_some());
            }
            Step::Idle(number) => {
                let (agent, _) = self.agent(number);
                self.app.world_mut().trigger(StopTurn::new(agent));
                run_until(&mut self.app, &self.wakes, |world| {
                    world.get::<ActiveTurn>(agent).is_none()
                });
            }
            Step::Gone(number) => {
                let (entity, _) = self.agent(number);
                self.app.world_mut().trigger(Retire { entity });
                self.app.world_mut().flush();
            }
        }
        self.app.update();
        self.app.update();
    }

    fn reached(&mut self, number: usize) -> Vec<String> {
        let (agent, _) = self.agent(number);
        let said = tools::conversation(self.app.world(), agent);
        said.into_iter().map(|(_, text)| text).collect()
    }

    fn told(&mut self, context: usize) -> usize {
        let Some((_, downs, told)) = self.lines.get_mut(context.wrapping_sub(1)) else {
            return 0;
        };
        let texts = downs
            .try_iter()
            .filter(|down| matches!(down, Down::Note(_) | Down::Result { .. }));
        *told += texts.count();
        *told
    }
}

#[test]
fn a_looked_up_target_alone_misroutes_what_waits() -> Result<(), String> {
    let mut found = Vec::new();
    for (name, trace) in ALL {
        let broken = play(trace, &mut Integrated::new()?).map_err(|why| why.to_string())?;
        found.extend(broken.into_iter().map(|what| format!("{name}: {what}")));
    }
    assert_eq!(
        found,
        [
            "display: voice 1 was told 1",
            "busy: `for one` reached [2], not [1]",
            "return: `waiting` reached [2], not [1]",
            "gone: `orphan` reached [2], not []",
        ]
    );
    Ok(())
}

/// The live model of an ordinary agent is told of every other agent, and of
/// what is on screen.
#[test]
fn a_new_context_is_told_the_roster_the_selection_and_earlier_words() -> Result<(), String> {
    let mut stage = Integrated::new()?;
    stage.act(Step::Target(2));
    let (agent, _) = stage.agent(2);
    let told = instructions(stage.app.world_mut(), agent, None);
    assert!(told.contains("Selected: agent 1 (main)."), "{told}");
    assert!(told.contains("Agent 1 (main) [selected]"), "{told}");
    // So is one that returns to an agent of what was said to it before.
    let mut stage = Integrated::new()?;
    stage.act(Step::Target(1));
    let (context, text) = (1, "earlier words");
    stage.act(Step::Heard { context, text });
    stage.act(Step::Target(2));
    stage.act(Step::Target(1));
    let (agent, _) = stage.agent(1);
    let told = instructions(stage.app.world_mut(), agent, None);
    assert!(told.contains("User: earlier words"), "{told}");
    Ok(())
}
