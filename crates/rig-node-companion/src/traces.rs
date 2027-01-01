//! Synthetic traces that any companion can be played and judged by.
//!
//! A trace has one step or expectation a line. Agents are numbered 1 and 2,
//! and voice contexts from 1 in the order they opened. [`play`] returns every
//! expectation that did not hold.

use std::fmt;

/// The agents of every trace.
pub const AGENTS: [usize; 2] = [1, 2];

/// The traces, by name.
pub const ALL: [(&str, &str); 5] = [
    ("display", include_str!("../traces/display.trace")),
    ("late", include_str!("../traces/late.trace")),
    ("busy", include_str!("../traces/busy.trace")),
    ("return", include_str!("../traces/return.trace")),
    ("gone", include_str!("../traces/gone.trace")),
];

/// What happens to a companion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step<'a> {
    /// The person looks at this agent.
    Display(usize),
    /// The person speaks to this agent from now on, with the microphone open.
    Target(usize),
    /// A voice context reports these words.
    Heard {
        context: usize,
        text: &'a str,
    },
    /// The agent works, so that it takes nothing in.
    Busy(usize),
    Idle(usize),
    /// The agent is closed.
    Gone(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Want<'a> {
    /// The words reached this agent once, and no other.
    Only(usize, &'a str),
    /// The words reached no agent.
    Never(&'a str),
    /// The words did not reach this agent.
    Not(usize, &'a str),
    /// This voice context was told nothing.
    Untold(usize),
}

enum Line<'a> {
    Step(Step<'a>),
    Want(Want<'a>),
}

/// The number of a line that is no step and no expectation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadLine(pub usize);

impl fmt::Display for BadLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {} of the trace cannot be read", self.0)
    }
}

impl std::error::Error for BadLine {}

/// A companion with its two agents.
pub trait Stage {
    fn act(&mut self, step: Step<'_>);
    /// What reached the agent, each message whole.
    fn reached(&mut self, agent: usize) -> Vec<String>;
    /// How many texts and tool outputs this voice context was told so far.
    fn told(&mut self, context: usize) -> usize;
}

fn read(line: &str) -> Option<Line<'_>> {
    let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
    let agent = || {
        rest.parse::<usize>()
            .ok()
            .filter(|agent| AGENTS.contains(agent))
    };
    let numbered = || {
        let (number, text) = rest.split_once(' ')?;
        Some((number.parse::<usize>().ok()?, text))
    };
    Some(match word {
        "display" => Line::Step(Step::Display(agent()?)),
        "target" => Line::Step(Step::Target(agent()?)),
        "busy" => Line::Step(Step::Busy(agent()?)),
        "idle" => Line::Step(Step::Idle(agent()?)),
        "gone" => Line::Step(Step::Gone(agent()?)),
        "heard" => {
            let (context, text) = numbered()?;
            Line::Step(Step::Heard { context, text })
        }
        "only" => {
            let (agent, text) = numbered()?;
            Line::Want(Want::Only(agent, text))
        }
        "never" => Line::Want(Want::Never(rest)),
        "not" => {
            let (agent, text) = numbered()?;
            Line::Want(Want::Not(agent, text))
        }
        "untold" => Line::Want(Want::Untold(rest.parse().ok()?)),
        _ => return None,
    })
}

/// Plays `trace` on `stage` and returns what did not hold, in order.
///
/// # Errors
/// [`BadLine`] for the first line that cannot be read. The lines before it
/// were played.
pub fn play(trace: &str, stage: &mut impl Stage) -> Result<Vec<String>, BadLine> {
    let mut broken = Vec::new();
    for (at, line) in trace.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match read(line).ok_or(BadLine(at + 1))? {
            Line::Step(step) => stage.act(step),
            Line::Want(Want::Untold(context)) => {
                let told = stage.told(context);
                if told > 0 {
                    broken.push(format!("voice {context} was told {told}"));
                }
            }
            Line::Want(Want::Not(agent, text)) => {
                if places(stage, text).contains(&agent) {
                    broken.push(format!("`{text}` reached {agent}"));
                }
            }
            Line::Want(Want::Only(agent, text)) => {
                let at = places(stage, text);
                if at != [agent] {
                    broken.push(format!("`{text}` reached {at:?}, not [{agent}]"));
                }
            }
            Line::Want(Want::Never(text)) => {
                let at = places(stage, text);
                if !at.is_empty() {
                    broken.push(format!("`{text}` reached {at:?}, not []"));
                }
            }
        }
    }
    Ok(broken)
}

/// The agents that `text` reached, one as often as it did.
fn places(stage: &mut impl Stage, text: &str) -> Vec<usize> {
    let mut at = Vec::new();
    for agent in AGENTS {
        let reached = stage.reached(agent);
        let times = reached.iter().filter(|said| *said == text).count();
        at.extend(std::iter::repeat_n(agent, times));
    }
    at
}
