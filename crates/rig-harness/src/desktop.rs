//! The desktop operator, which a desktop plugin makes and a voice front
//! speaks for, neither knowing the other.

use bevy_ecs::prelude::*;

/// On the agent that works on the user's desktop. `/desktop <task>` gives it
/// work. It has no number: the user speaks of the desktop, not of an agent.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DesktopOperator;
