//! `--demo`: a scripted tour that plays the plugin's side of the protocol.

use rig_companion_proto::hud::{
    AgentPip, CompanionState, HudToPlugin, Mode, PipState, PluginToHud, Rect, Rgba, Shape, Speaker,
};

use crate::exit;
use crate::ipc::hard_exit;
use crate::model::Hud;

const EMBER: Rgba = Rgba([255, 122, 61, 255]);
const SKY: Rgba = Rgba([110, 168, 255, 255]);
const LEMON: Rgba = Rgba([255, 214, 64, 255]);

enum Step {
    /// Seconds after the previous step, then these messages.
    Then(f64, Vec<PluginToHud>),
    /// Hold the script until the card is answered, or has run out.
    Answered,
}

#[derive(Default)]
pub struct Demo {
    steps: std::collections::VecDeque<Step>,
    last: f64,
    seq: u64,
    lap: u32,
    paused: Option<CompanionState>,
    heard: Vec<HudToPlugin>,
}

fn say(text: &str) -> PluginToHud {
    PluginToHud::Say { text: text.into(), ttl_ms: None }
}

fn state(state: CompanionState) -> PluginToHud {
    PluginToHud::State { state }
}

fn heard(speaker: Speaker, text: &str, is_final: bool) -> PluginToHud {
    PluginToHud::Transcript { speaker, text: text.into(), is_final }
}

fn agent(i: u32, state: PipState, active: bool) -> AgentPip {
    AgentPip { id: i.to_string(), name: format!("agent {i}"), state, active }
}

impl Demo {
    pub fn play(&mut self, hud: &mut Hud) {
        for msg in std::mem::take(&mut self.heard) {
            self.react(hud, msg);
        }
        if self.steps.is_empty() {
            self.steps = script(hud, self.lap).into();
            self.last = hud.t;
            self.lap += 1;
        }
        if self.paused.is_some() {
            self.last = hud.t;
            return;
        }
        while let Some(step) = self.steps.front() {
            match step {
                Step::Then(delay, _) if hud.t < self.last + delay => return,
                Step::Answered if hud.confirm.is_some() => return,
                _ => {}
            }
            self.last = hud.t;
            if let Some(Step::Then(_, msgs)) = self.steps.pop_front() {
                for msg in msgs {
                    self.send(hud, msg);
                }
            }
        }
    }

    fn send(&mut self, hud: &mut Hud, msg: PluginToHud) {
        self.seq += 1;
        hud.apply(self.seq, msg);
    }

    pub fn hear(&mut self, msgs: Vec<HudToPlugin>) {
        // Stop is not something to get around to.
        if msgs.iter().any(|m| matches!(m, HudToPlugin::UserStop { .. })) {
            hard_exit(exit::OK);
        }
        self.heard.extend(msgs);
    }

    fn react(&mut self, hud: &mut Hud, msg: HudToPlugin) {
        match msg {
            HudToPlugin::UserTogglePause { .. } => match self.paused.take() {
                Some(was) => self.send(hud, state(was)),
                None => {
                    self.paused = Some(hud.state.clone());
                    self.send(hud, state(CompanionState::Paused));
                }
            },
            HudToPlugin::ConfirmDecision { approved, elapsed_ms, .. } => {
                let text = if approved {
                    format!("Approved after {:.1} s. On it!", f64::from(elapsed_ms) / 1000.0)
                } else {
                    "Not doing that, then.".into()
                };
                self.send(hud, PluginToHud::Say { text, ttl_ms: Some(2600) });
            }
            _ => {}
        }
    }
}

fn script(hud: &Hud, lap: u32) -> Vec<Step> {
    use CompanionState as S;
    use Step::{Answered, Then};
    let s = hud.screen;
    let at = |x: f32, y: f32| (s.min.x + s.width() * x, s.min.y + s.height() * y);
    let fly = |x: f32, y: f32| {
        let (x, y) = at(x, y);
        PluginToHud::MoveTo { x, y, monitor: None, ripple: true }
    };
    let ink = |id: &str, shape: Shape, color: Rgba| PluginToHud::Draw {
        id: id.into(),
        shape,
        color,
        ttl_ms: None,
        clip: None,
    };
    let mic = |level: f32| state(S::Listening { mic_level: Some(level) });
    let (cx, cy) = at(0.30, 0.34);
    let (tx, ty) = at(0.62, 0.30);
    let (hx, hy) = at(0.56, 0.50);

    let mut steps = vec![
        Then(if lap == 0 { 0.6 } else { 1.0 }, vec![
            state(S::Idle),
            PluginToHud::ModeChanged { mode: Mode::Guide },
            PluginToHud::Say {
                text: "Hi! Pick me up and give me a throw.".into(),
                ttl_ms: Some(4200),
            },
        ]),
        Then(4.6, vec![fly(0.5, 0.62)]),
        Then(0.9, vec![mic(0.1), heard(Speaker::User, "Where", false)]),
    ];
    let words = ["Where do", "Where do I turn", "Where do I turn on dark", "Where do I turn on dark mode?"];
    for (i, text) in words.into_iter().enumerate() {
        for j in 0..4 {
            let level = 0.25 + 0.7 * ((i * 4 + j) as f32 * 1.9).sin().abs();
            steps.push(Then(0.11, vec![mic(level)]));
        }
        steps.push(Then(0.05, vec![heard(Speaker::User, text, i + 1 == words.len())]));
    }
    steps.extend([
        Then(0.9, vec![state(S::Thinking)]),
        Then(2.6, vec![
            state(S::Working { label: "Pointing it out".into(), agent_id: "1".into() }),
            PluginToHud::Roster {
                agents: vec![
                    agent(1, PipState::Working, true),
                    agent(2, PipState::Working, false),
                    agent(3, PipState::Waiting, false),
                    agent(4, PipState::Done, false),
                ],
            },
            fly(0.36, 0.52),
        ]),
        Then(0.7, vec![
            ink("circle", Shape::Circle { cx, cy, r: 62.0 }, EMBER),
            say("Open the menu in this corner first."),
        ]),
        Then(2.4, vec![ink("arrow", Shape::Arrow { from: [cx + 84.0, cy - 6.0], to: [tx - 100.0, ty] }, SKY)]),
        Then(0.6, vec![ink("box", Shape::Rect {
            rect: Rect { x: tx - 88.0, y: ty - 26.0, w: 176.0, h: 52.0 },
        }, SKY)]),
        Then(0.5, vec![ink("label", Shape::Label { at: [tx, ty + 54.0], text: "Appearance".into() }, SKY)]),
        Then(1.2, vec![
            fly(0.70, 0.62),
            ink("mark", Shape::Highlight {
                rect: Rect { x: hx - 120.0, y: hy - 15.0, w: 240.0, h: 30.0 },
            }, LEMON),
            say("Then flip this switch. Clicks go straight through my ink."),
        ]),
        Then(4.2, vec![
            PluginToHud::ClearInk { id: None },
            PluginToHud::ClearBubble,
            PluginToHud::ModeChanged { mode: Mode::Drive },
            state(S::WaitingConfirm),
            PluginToHud::ShowConfirm {
                review_id: format!("demo-{lap}"),
                nonce: format!("demo-nonce-{lap}"),
                summary: "Click “Dark” in Settings → Appearance and close the window.".into(),
                countdown_ms: 14_000,
                settle_ms: 500,
                approve_enabled: true,
            },
        ]),
        Answered,
        Then(0.1, vec![state(S::Working { label: "Switching to dark".into(), agent_id: "1".into() })]),
        Then(2.4, vec![
            PluginToHud::ModeChanged { mode: Mode::Background },
            state(S::Error { msg: "Settings closed on me".into() }),
        ]),
        Then(2.6, vec![state(S::Thinking), fly(0.52, 0.45)]),
        Then(1.6, vec![
            PluginToHud::Roster { agents: Vec::new() },
            PluginToHud::ModeChanged { mode: Mode::Guide },
            state(S::Done { summary: "Dark mode is on".into() }),
            PluginToHud::Say { text: "All done!".into(), ttl_ms: Some(3000) },
        ]),
        Then(5.0, vec![fly(0.88, 0.78)]),
        Then(1.0, vec![state(S::Idle)]),
        Then(6.0, vec![]),
    ]);
    steps
}
