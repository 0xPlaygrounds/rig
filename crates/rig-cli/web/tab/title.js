// Only the live tab's own snapshot can set the window title. Neither an editable
// page nor a hidden trial supplies text for the window manager.
export function title(agents) {
  const states = new Set(agents.filter(agent => !agent.of).map(agent => agent.old ? 'Unknown' : agent.state))
  const activity = states.has('Waiting') ? 'needs you'
    : states.has('Working') || states.has('Starting') ? 'working'
    : states.has('Failed') ? 'error'
    : states.has('Unknown') || states.has('Uncertain') ? 'unknown'
    : 'idle'
  const next = `Rig · ${activity}`
  if (document.title !== next) document.title = next
}
