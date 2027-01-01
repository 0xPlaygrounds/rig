# Rig nodes: a design and experiment brief

**Proposal, not current behavior.** Give agents a lifetime independent of windows and connections. Keep their context bounded by the session the user chose. A laptop should be able to show work on several machines, speak to one agent and watch another, even when the machines have different plugins. Starting fresh should never require restarting the infrastructure.

## The experience that decides the design

Pair a laptop with a headless machine. From the laptop, start a session on each. Ask a remote agent to use a plugin absent from the laptop. Pin the fox to that agent, speak to it, then type to it in the graphical client. Both exchanges appear once in the same conversation. Watch a different agent without redirecting the microphone.

Have the agent change a panel in the client. Rehearse the change on synthetic data, promote it, then try a broken edit. The working panel survives. Close the window and keep talking through the fox. Disconnect the laptop during a remote turn. Reconnect from the terminal and recover the result without repeating the action. Reopen the graphical client and see the same state. Replace the companion with a fresh agent while the old one keeps working. No old conversation follows it.

## What owns what

- **Node.** A per-user daemon owns pairing, authorization, session discovery and supervision. Iroh is the only network stack for Rig peers. Local clients use the same application protocol. A peer identity identifies a machine, not permission to use every capability on it.
- **Session.** One authoritative owner runs the agents, tools and host-installed plugins and persists their history. Start with an independently supervised process per active session. A lost client is not a shutdown signal. A session crash is different: restore durable history and flag uncertain external effects, never silently retry them.
- **Agent.** One kind of agent, with independent context and explicit grants. Delegation and coordination are behaviors. No reserved agent number. Preserve historical conversations and references when removing special cases.
- **Workspace.** A client organizes references across nodes. A displayed conversation and a companion target are separate selections. Each identifies a node, session and agent. Changing focus grants nothing. If a target disappears, stop sending and show why. Never silently retarget speech.
- **Companion.** A native desktop process owns the fox, hotkeys, local microphone, playback and interruption. Default to the first ordinary agent of a fresh session. Let the user pin or replace it. Switching targets ends the old live voice context. Late audio, transcripts and tool results must not enter the new one. Local input can revoke desktop control without waiting for the network.
- **Interfaces.** Terminal and graphical clients consume the same versioned commands, snapshots and ordered events. Specify command IDs, replay cursors, stale-cursor recovery, cancellation and bounded backpressure. Transfer large objects separately from interactive traffic. Do not expose raw ECS state or session logs as the wire format.
- **Programmability.** Keep the trusted Rust shell small. Let users replace HTML, CSS and JavaScript without restarting sessions. Keep headless automation independent of the browser. Remote panels get isolated, scoped APIs, not ambient access to the client, credentials or other nodes. Rehearsal checks functionality, not trust. A headless node needs no display or audio stack.

## How to choose an implementation

Keep the experience fixed and let the internals compete. Start with the smallest adaptation of the existing harness as the control. Compare it with a more aggressive separation of session execution and client state. Both must run the same real turn through a disconnect, an approval and a companion switch before either grows a full UI.

| Decision | Matched comparison | Evidence that matters |
| --- | --- | --- |
| Execution and protocol | Adapt existing fronts vs build a dedicated session view | Lost or duplicated actions, recovery time, idle cost, changes required in unrelated plugins |
| Web shell | Existing [Servo experiment](https://github.com/0xPlaygrounds/rig/pull/3951) vs embedded Chromium, same app and traces | Input to paint, long chats, accessibility, safe edits, recovery, memory, distribution size |
| Companion | Existing integrated behavior vs independent client | Wrong-target events, interruption delay, device release, behavior with the GUI closed |
| Scripting | Small native API vs capability-scoped headless JS using the same tasks | Unseen automations completed, new privileged API required, startup cost, isolation |

Use the current native UI as a performance and behavior baseline, not a third proposed web engine. Measure Iroh loopback against direct calls to quantify overhead, not to introduce another network protocol. Measure direct and relayed paths separately. Validate real hardware claims on real hardware, not software-rendered CI.

### Search and verification

1. Before candidates run, freeze the baseline revision, workload families, metrics, resource ceilings and rejection criteria. Give competing implementations equal engineering and CI budgets. Keep an independent evaluator responsible for hidden cases.
2. Build a deterministic harness with recorded model output, synthetic secrets, fault injection and an external ledger of effects. Plant a duplicate command, a stale approval and a misrouted transcript. Reject the harness if it misses any of them.
3. Generate candidates independently. Run cheap checks first. Shrink counterexamples, add them to development cases and retain distinct promising designs, not just the current fastest. Spend further trials on uncertain decisions. Stop a branch when it violates a hard invariant it cannot repair within budget.
4. Split by whole task, plugin, session and failure family, not random events from the same trace. Tune on development cases, select on validation, then freeze the integrated candidate. Keep final scenarios and seeds outside implementer access. If a final case informs a fix, retire it to regression coverage and draw a fresh holdout.
5. Repeat matched trials in randomized order. Report independent run counts, paired differences, uncertainty, tail latency and worst groups. Compare combined winners against the simplest working system and remove each expensive mechanism in turn. Reproduce decisive results independently.
6. Data loss, unauthorized access, cross-context leakage and duplicate external effects disqualify a candidate regardless of speed. Among survivors prefer the smallest maintainable design unless a measured advantage warrants the extra machinery. Publish tradeoffs rather than hiding them in one score.

## Delivery

Use disposable branches and draft experiment PRs for CI. Keep one integration PR as the complete, runnable product and the place to compare results. Do not merge competing spikes. Offer a second product candidate only for a genuine user-facing tradeoff that survives validation. Split independently useful prerequisites out for review if necessary, while keeping the integration branch runnable.

The first milestone is the smallest risky crossing: two nodes, two ordinary agents, independent chat and companion targets, a real remote turn and reconnection. The final gate is the full experience above, plus old-session recovery, plugin compatibility decisions, migration instructions, rollback and an independent review. Remove superseded paths only after their replacements demonstrate the required behavior. No automatic merge or changes to live user data.
