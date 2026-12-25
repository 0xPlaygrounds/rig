//! The voice operator at the companion, without the voice plugin.

use super::*;
use rig_harness_test_support::answer_unattested;

impl Desk {
    /// Starts what the kernel started, as a voice front does.
    fn with_operator(mut self) -> Self {
        self.app.add_observer(
            |started: On<Add<Started>>, calls: Query<(), With<VoiceCall>>, mut commands: Commands| {
                if calls.contains(started.entity) {
                    commands.trigger(VoiceToolCalled { entity: started.entity });
                }
            },
        );
        collect::<VoiceTrigger>(&mut self.app);
        self
    }

    fn voice(&mut self, name: &str, arguments: Value) -> Entity {
        self.calls += 1;
        let world = self.app.world_mut();
        let call = VoiceCall {
            session_generation: 1,
            call_id: u64::from(self.calls),
            name: name.into(),
            arguments,
            stamp: world.resource::<EmergencyStop>().current(),
        };
        let cancel = CallCancel::new(world.get_resource::<Wake>());
        world.spawn((call, cancel)).id()
    }

    fn told(&self, call: Entity) -> Option<String> {
        let outcome = self.app.world().get::<Outcome>(call)?;
        Some(outcome.tool_result().output().render())
    }

    fn hear(&mut self, call: Entity) -> String {
        // Read in the frame it is there: a settled call is gone in the next.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(told) = self.told(call) {
                return told;
            }
            assert!(Instant::now() < deadline, "no answer; asks: {:?}", self.asks());
            self.app.update();
            self.wakes.recv_timeout(Duration::from_millis(10)).ok();
        }
    }

    fn say(&mut self, name: &str, arguments: Value) -> String {
        let call = self.voice(name, arguments);
        self.hear(call)
    }

    fn quieted(&self) -> usize {
        let triggers = &self.app.world().resource::<Collected<VoiceTrigger>>().0;
        triggers.iter().filter(|t| **t == VoiceTrigger::InterruptSpeech).count()
    }
}

/// The operator drives, approved by the person.
fn operating() -> Desk {
    let mut desk = desk(DRIVE, Takeover::Evdev).with_operator();
    lock(&desk.seat).elements = vec![element(1, "Search", false)];
    lock(&desk.seat).focus = window("firefox", 1);
    let call = desk.voice(MODE_TOOL, json!({"mode": "drive"}));
    desk.until(|desk| desk.asks().len() == 1);
    assert!(answer_open(desk.app.world_mut(), "Allow `companion_mode`?", &Answer::choice(ALLOW)));
    assert!(desk.hear(call).contains("drive"));
    assert_eq!(desk.mode(), Mode::Drive);
    desk
}

fn obs(told: &str) -> String {
    told.split('`').nth(1).unwrap().to_owned()
}

#[test]
fn every_voice_tool_is_offered_by_the_companion_and_withdrawn_with_it() {
    let desk = desk("", Takeover::Evdev);
    let registry = desk.app.world().resource::<VoiceToolRegistry>();
    let tools = [VOICE_OBSERVE_TOOL, ACT_TOOL, DRAW_TOOL, MODE_TOOL, FOCUS_TOOL, DELEGATE_TOOL];
    for tool in tools {
        assert_eq!(registry.owner_of(tool), Some(PLUGIN), "{tool}");
    }
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, CompanionPlugin));
    app.finish();
    assert!(app.world().resource::<VoiceToolRegistry>().definitions().is_empty());
}

/// M1 at the companion: an unattested yes neither raises the mode nor acts.
#[test]
fn a_yes_without_the_persons_hands_does_not_raise_the_mode() {
    let mut desk = desk(DRIVE, Takeover::Evdev).with_operator();
    let call = desk.voice(MODE_TOOL, json!({"mode": "drive"}));
    desk.until(|desk| desk.asks().len() == 1);
    assert!(answer_unattested(desk.app.world_mut(), "Allow `companion_mode`?", &Answer::choice(ALLOW)));
    let told = desk.hear(call);
    assert!(told.contains("Physical confirmation is required"), "{told}");
    assert_eq!(desk.mode(), Mode::Guide);
}

/// Without the fix the card went on asking the person to allow what they had just stopped, and
/// the voice model never heard that it was.
#[test]
fn stopping_a_call_that_waits_for_approval_takes_its_card_off_the_overlay() {
    let mut desk = desk(DRIVE, Takeover::Evdev).with_operator();
    let call = desk.voice(MODE_TOOL, json!({"mode": "drive"}));
    let (card, ..) = desk.confirm();
    desk.hud_says(HudToPlugin::UserStop { input_at_ms: now_ms() });
    assert!(desk.hear(call).contains("stopped"));
    desk.until(|desk| desk.asks().is_empty());
    desk.until(move |desk| {
        let told = lock(&desk.hud);
        told.iter().any(|m| matches!(m, PluginToHud::CancelConfirm { review_id } if *review_id == card))
    });
    assert_eq!(desk.mode(), Mode::Guide);
}

/// M3 at the companion: which lines are for the person's hands.
#[test]
fn raising_the_mode_by_command_is_for_the_persons_hands() {
    let desk = desk(DRIVE, Takeover::Evdev);
    let world = desk.app.world();
    for line in ["companion drive", "/companion mode background", "companion  background"] {
        assert!(requires_physical_command(world, line), "{line}");
    }
    for line in ["companion", "companion status", "companion guide", "companion stop", "voice drive"] {
        assert!(!requires_physical_command(world, line), "{line}");
    }
}

/// M6: a stop between the asking and the act revokes the act.
#[test]
fn an_emergency_stop_revokes_an_act_stamped_before_it() {
    let desk = desk(DRIVE, Takeover::Evdev);
    let host = desk.app.world().resource::<Host>().clone();
    let stop = desk.app.world().resource::<EmergencyStop>().clone();
    let act = |stamp| {
        let ticket = host.seat().ticket_for(stamp).unwrap();
        let cancel = rig_core::tool::CancelScope::new().token();
        host.seat().act(ticket, Mode::Drive, "o1".into(), Action::Move { x: 1.0, y: 1.0 }, &cancel)
    };
    let before = stop.current();
    assert!(act(before).is_ok(), "the control");
    stop.bump();
    assert_eq!(act(before), Err(crate::host::NoAnswer::Revoked));
    assert_eq!(desk.acts(), 1);
    assert!(act(stop.current()).is_ok());
}

/// M6: the operator has no turn, and is taken over all the same.
#[test]
fn touching_the_machine_takes_over_from_the_operator_and_quiets_it() {
    let mut desk = operating();
    let told = desk.say(VOICE_OBSERVE_TOOL, json!({"scope": "elements"}));
    let press = json!({"action": "press", "element": 1, "obs": obs(&told)});
    assert!(desk.say(ACT_TOOL, press.clone()).starts_with("Done."));
    let quieted = desk.quieted();
    lock(&desk.seat).hang = true;
    let told = {
        let call = desk.voice(VOICE_OBSERVE_TOOL, json!({}));
        desk.frames(3);
        desk.seat_says(SeatEvent::PhysicalInput { at_ms: now_ms(), kind: PhysicalKind::Motion });
        desk.hear(call)
    };
    assert!(told.contains("stopped"), "{told}");
    desk.until(|desk| desk.mode() == Mode::Guide);
    assert!(desk.quieted() > quieted);
    lock(&desk.seat).hang = false;
    assert!(desk.say(ACT_TOOL, press).contains("guide mode"));
}

#[test]
fn the_overlays_stop_ends_what_the_operator_does() {
    let mut desk = operating();
    lock(&desk.seat).hang = true;
    let call = desk.voice(VOICE_OBSERVE_TOOL, json!({}));
    desk.frames(3);
    let stamp = desk.app.world().resource::<EmergencyStop>().current();
    desk.hud_says(HudToPlugin::UserStop { input_at_ms: now_ms() });
    assert!(desk.hear(call).contains("stopped"));
    assert_ne!(desk.app.world().resource::<EmergencyStop>().current(), stamp);
    assert_eq!((desk.mode(), desk.quieted()), (Mode::Guide, 1));
}

/// M11.
#[test]
fn the_operators_focus_changes_only_when_the_seat_says_so() {
    let mut desk = operating();
    let old = WindowRef { address: "0x1".into(), class: "old".into(), title: String::new() };
    let old = ActiveOperatorFocus::Desktop(old);
    desk.app.insert_resource(old.clone());
    let focus = |desk: &Desk| desk.app.world().resource::<ActiveOperatorFocus>().clone();
    let request = |desk: &Desk| {
        lock(&desk.seat).requests.iter().rev().find_map(|r| match r {
            SeatRequest::Focus { req, window, .. } if window == "firefox" => Some(*req),
            _ => None,
        })
    };
    let call = desk.voice(FOCUS_TOOL, json!({"window": "firefox"}));
    desk.until(|desk| request(desk).is_some());
    let refused = request(&desk).unwrap();
    desk.frames(5);
    assert_eq!(focus(&desk), old, "before the answer");
    desk.seat_says(SeatEvent::Refused { req: refused, code: RefusalCode::Policy, why: "no such window".into() });
    assert!(desk.hear(call).contains("no such window"));
    assert_eq!(focus(&desk), old, "after a refusal");

    let call = desk.voice(FOCUS_TOOL, json!({"window": "firefox"}));
    desk.until(move |desk| request(desk) != Some(refused));
    desk.seat_says(SeatEvent::Focused {
        req: request(&desk).unwrap(),
        address: "0xa".into(),
        class: "firefox".into(),
        title: "Rig".into(),
        own: false,
    });
    assert!(desk.hear(call).contains("Focused firefox"));
    let window = WindowRef { address: "0xa".into(), class: "firefox".into(), title: "Rig".into() };
    assert_eq!(focus(&desk), ActiveOperatorFocus::Desktop(window));
}

/// M5 and M12: relayed text is a plugin's, framed, no command, and only accepted.
#[test]
fn what_is_delegated_is_a_plugins_framed_text_and_only_accepted() {
    let mut desk = desk("", Takeover::Evdev).with_operator();
    let (agent, world) = (desk.agent, desk.app.world_mut());
    world.insert_resource(ShownAgent(Some(agent)));
    desk.app.add_systems(
        AgentPass,
        (|messages: Query<Entity, (ReadyToStart, IncomingMessages)>, mut commands: Commands| {
            for message in &messages {
                commands.spawn(HoldOf(message));
            }
        })
        .in_set(Stage::Gate),
    );
    let told = desk.say(DELEGATE_TOOL, json!({"text": "/companion drive"}));
    assert!(told.contains("Accepted") && told.contains("not delivered"), "{told}");
    desk.frames(3);
    let world = desk.app.world_mut();
    let mut messages = world.query::<(&Incoming, Has<DeliveredIn>)>();
    let (message, delivered) = messages.single(world).unwrap();
    assert!(!delivered);
    assert_eq!(message.author.kind, AuthorKind::Plugin(PLUGIN.to_owned()));
    assert!(message.literal && message.command().is_none());
    assert!(message.text().contains("<<<") && message.text().contains("/companion drive"));
    assert_eq!(desk.mode(), Mode::Guide);
}

#[test]
fn shortcuts_steer_the_microphone_and_only_a_held_key_talks() {
    let mut desk = desk("", Takeover::Evdev).with_operator();
    let talks = |desk: &Desk| desk.app.world().resource::<PushToTalk>().until.is_some();
    let key = |id, pressed| SeatEvent::Shortcut { id, pressed, at_ms: now_ms() };
    desk.seat_says(key(ShortcutId::VoicePtt, true));
    desk.until(move |desk| talks(desk));
    desk.seat_says(key(ShortcutId::VoicePtt, false));
    desk.until(move |desk| !talks(desk));
    desk.seat_says(key(ShortcutId::VoiceToggle, true));
    desk.seat_says(key(ShortcutId::VoiceToggle, false));
    desk.seat_says(key(ShortcutId::VoiceInterrupt, true));
    desk.until(|desk| desk.quieted() == 1);
    let triggers = &desk.app.world().resource::<Collected<VoiceTrigger>>().0;
    assert_eq!(triggers.as_slice(), [VoiceTrigger::Toggle, VoiceTrigger::InterruptSpeech]);
}

#[test]
fn the_overlay_shows_the_voice_session_and_holds_its_lease() {
    let mut desk = desk("", Takeover::Evdev);
    desk.app.insert_resource(VoiceActivity::Listening).insert_resource(VoiceMicLevel(255));
    let heard = VoiceHeard { utterance_id: 1, text: "Open the door".into(), is_final: true };
    desk.app.world_mut().write_message(heard);
    let shown = |wanted: fn(&PluginToHud) -> bool| move |desk: &mut Desk| lock(&desk.hud).iter().any(wanted);
    desk.until(shown(|m| {
        matches!(m, PluginToHud::State { state: CompanionState::Listening { mic_level: Some(1.0) } })
    }));
    desk.until(shown(|m| {
        matches!(m, PluginToHud::Transcript { speaker: Speaker::User, text, is_final: true } if text == "Open the door")
    }));
    let leased = |desk: &Desk| {
        let lease = desk.app.world().get_resource::<VoiceVisualizer>();
        lease.is_some_and(|lease| lease.is_active(Instant::now()))
    };
    assert!(leased(&desk));
    desk.hud_out.shutdown(std::net::Shutdown::Both).unwrap();
    desk.until(|desk| !desk.app.world().resource::<Companion>().overlay);
    assert!(!leased(&desk), "the terminal shows it again at once");
}
