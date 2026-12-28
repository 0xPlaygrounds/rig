//! Tries an interface before it takes the window: starts it where nobody
//! sees it, plays a short conversation to it, types a message into it as a
//! person would and waits for the page to send it. Runs in a process of its
//! own, so an interface that hangs or crashes Servo harms nobody.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::{Duration, Instant};

use serde_json::Value;
use servo::{
    DevicePoint, EventLoopWaker, InputEvent, JSValue, Key, KeyState, KeyboardEvent, MouseButton,
    MouseButtonAction, MouseButtonEvent, MouseMoveEvent, NamedKey, SoftwareRenderingContext,
};
use winit::dpi::PhysicalSize;

use crate::engine::{Engine, Event, Page};
use crate::wire::{Action, Agent, Item, Message};

const START: Duration = Duration::from_secs(10);
const ANSWER: Duration = Duration::from_secs(5);
/// How long an error still has to come after a step went well.
const GRACE: Duration = Duration::from_millis(300);
const SIZE: PhysicalSize<u32> = PhysicalSize::new(1000, 700);

const TYPED: &str = "typed by the rehearsal";
const SAID: &str = "rehearsal-answer";
const STREAMED: &str = "rehearsal-stream";
const OTHER: &str = "rehearsal-other-agent";

/// The middle of each text box a person could see.
const BOXES: &str = "[...document.querySelectorAll('textarea, input, [contenteditable]')]
    .map(box => box.getBoundingClientRect())
    .filter(({ width, height }) => width > 20 && height > 5)
    .map(({ x, y, width, height }) => [x + width / 2, y + height / 2])";

#[derive(Clone)]
struct Waker(SyncSender<()>);

impl EventLoopWaker for Waker {
    fn clone_box(&self) -> Box<dyn EventLoopWaker> {
        Box::new(self.clone())
    }

    fn wake(&self) {
        self.0.try_send(()).ok();
    }
}

struct Stage {
    engine: Engine,
    page: Page,
    wakes: Receiver<()>,
    actions: Vec<Value>,
}

/// Rehearses the interface in `dir`.
///
/// # Errors
///
/// What the interface did wrong, for the person or the agent who wrote it.
pub fn rehearse(dir: PathBuf) -> Result<(), String> {
    let context = SoftwareRenderingContext::new(SIZE)
        .map_err(|error| format!("Servo could not start: {error:?}"))?;
    let (sender, wakes) = sync_channel(1);
    let engine = Engine::new(Rc::new(context), Box::new(Waker(sender)));
    let page = engine.open(1, dir, 1.0).ok_or("Servo could not start")?;
    page.view.show();
    page.view.set_focused(true);
    let mut stage = Stage {
        engine,
        page,
        wakes,
        actions: Vec::new(),
    };
    let ready = |stage: &mut Stage| Ok(stage.actions.iter().any(|action| is(action, "ready")));
    stage.until(START, "It never called rig.listen", ready)?;

    stage.tell(&conversation("one", SAID))?;
    stage.shows(SAID)?;
    stage.tell(&[Message::Live {
        fresh: true,
        thought: String::new(),
        text: STREAMED.to_owned(),
        tools: Vec::new(),
    }])?;
    stage.shows(STREAMED)?;
    stage.types()?;
    stage.tell(&conversation("two", OTHER))?;
    stage.shows(OTHER)?;
    stage.painted()?;
    stage.wait(GRACE)
}

/// Two agents, `shown` on screen, whose answer is `said`.
fn conversation(shown: &str, said: &str) -> Vec<Message> {
    let agent = |id: &str| Agent {
        id: id.to_owned(),
        name: format!("agent {id}"),
        parent: None,
        model: None,
        status: "idle".to_owned(),
        busy: false,
    };
    let items = vec![
        Item::User {
            text: "Hello".to_owned(),
            from: None,
        },
        Item::Thought {
            text: "Think.".to_owned(),
        },
        Item::Tool {
            name: "read".to_owned(),
            args: "{\"path\":\"a.rs\"}".to_owned(),
            output: Some("fn main() {}".to_owned()),
            failed: false,
        },
        Item::Text {
            text: format!("{said}\n\n```rust\nfn main() {{}}\n```"),
        },
    ];
    vec![
        Message::Hello {
            draft: String::new(),
        },
        Message::Agents {
            shown: Some(shown.to_owned()),
            agents: vec![agent("one"), agent("two")],
        },
        Message::Items {
            agent: shown.to_owned(),
            at: 0,
            items,
        },
    ]
}

fn is(action: &Value, name: &str) -> bool {
    action.get("t").and_then(Value::as_str) == Some(name)
}

impl Stage {
    /// Lets the page work until `done`, or fails with `why`.
    fn until(
        &mut self,
        limit: Duration,
        why: &str,
        mut done: impl FnMut(&mut Self) -> Result<bool, String>,
    ) -> Result<(), String> {
        let end = Instant::now() + limit;
        loop {
            self.turn()?;
            if done(self)? {
                return Ok(());
            }
            if Instant::now() > end {
                return Err(format!("{why} (waited {} s).", limit.as_secs()));
            }
        }
    }

    /// One turn of the page. An error it reports ends the rehearsal.
    fn turn(&mut self) -> Result<(), String> {
        self.wakes.recv_timeout(Duration::from_millis(5)).ok();
        for (_, event) in self.engine.turn() {
            match event {
                Event::Said(action) if is(&action, "error") => {
                    let why = action.get("why").and_then(Value::as_str);
                    return Err(why.unwrap_or("An error").to_owned());
                }
                Event::Said(action) => self.actions.push(action),
                Event::Took(Err(why)) => return Err(why),
                Event::Took(Ok(())) => {}
                Event::Crashed(why) => return Err(format!("Servo crashed: {why}")),
            }
        }
        if self.engine.painted() {
            self.page.view.paint();
        }
        Ok(())
    }

    fn wait(&mut self, time: Duration) -> Result<(), String> {
        let end = Instant::now() + time;
        while Instant::now() < end {
            self.turn()?;
        }
        Ok(())
    }

    fn tell(&mut self, messages: &[Message]) -> Result<(), String> {
        let text = serde_json::to_string(messages).map_err(|error| error.to_string())?;
        self.page.give(&text);
        Ok(())
    }

    fn ask(&mut self, script: &str) -> Result<JSValue, String> {
        let slot = Rc::new(RefCell::new(None));
        let answer = slot.clone();
        self.page.ask(script, move |result| {
            answer.replace(Some(result));
        });
        let mut found = None;
        self.until(ANSWER, "A script of its own keeps it busy", |_| {
            found = slot.take();
            Ok(found.is_some())
        })?;
        found.unwrap_or_else(|| Err("no answer".to_owned()))
    }

    fn text(&mut self) -> Result<String, String> {
        match self.ask("document.body?.innerText ?? ''")? {
            JSValue::String(text) => Ok(text),
            _ => Ok(String::new()),
        }
    }

    fn shows(&mut self, word: &str) -> Result<(), String> {
        let end = Instant::now() + ANSWER;
        loop {
            let text = self.text()?;
            if text.contains(word) {
                return Ok(());
            }
            if Instant::now() > end {
                let end: String = text.chars().take(400).collect();
                return Err(format!(
                    "It starts, but does not show what it is told: {word} never appeared. \
                     The page says:\n{end}"
                ));
            }
            self.wait(Duration::from_millis(20))?;
        }
    }

    /// Clicks each text box, types and presses Enter, until the page sends
    /// what was typed.
    fn types(&mut self) -> Result<(), String> {
        let JSValue::Array(boxes) = self.ask(BOXES)? else {
            return Err("It has no text box, so nobody could type to an agent".to_owned());
        };
        for place in boxes {
            let JSValue::Array(place) = place else {
                continue;
            };
            let [JSValue::Number(x), JSValue::Number(y)] = place.as_slice() else {
                continue;
            };
            self.click(*x as f32, *y as f32);
            for letter in TYPED.chars() {
                self.press(Key::Character(letter.to_string()));
            }
            self.press(Key::Named(NamedKey::Enter));
            let wanted = Action::Prompt {
                agent: "one".to_owned(),
                text: TYPED.to_owned(),
            };
            let sent = |stage: &mut Self| {
                let mut asked = stage.actions.iter().cloned();
                Ok(asked.any(|it| serde_json::from_value(it).is_ok_and(|it: Action| it == wanted)))
            };
            match self.until(ANSWER, "", sent) {
                Ok(()) => return Ok(()),
                Err(why) if why.starts_with(" (") => {}
                Err(why) => return Err(why),
            }
        }
        Err(
            "It starts, but nobody could talk to an agent: a message was typed into each visible \
             text box and sent with Enter, and the page never sent it to Rig"
                .to_owned(),
        )
    }

    fn click(&self, x: f32, y: f32) {
        let point = DevicePoint::new(x, y);
        let view = &self.page.view;
        view.notify_input_event(InputEvent::MouseMove(MouseMoveEvent::new(point.into())));
        for action in [MouseButtonAction::Down, MouseButtonAction::Up] {
            let click = MouseButtonEvent::new(action, MouseButton::Primary, point.into());
            view.notify_input_event(InputEvent::MouseButton(click));
        }
    }

    fn press(&self, key: Key) {
        for state in [KeyState::Down, KeyState::Up] {
            let event = KeyboardEvent::from_state_and_key(state, key.clone());
            self.page
                .view
                .notify_input_event(InputEvent::Keyboard(event));
        }
    }

    /// Fails for a page of one color, whose text nobody can read.
    fn painted(&mut self) -> Result<(), String> {
        let slot = Rc::new(RefCell::new(None));
        let picture = slot.clone();
        self.page.view.take_screenshot(None, move |result| {
            picture.replace(Some(result));
        });
        let mut colors = BTreeSet::new();
        self.until(ANSWER, "It was never drawn", |_| {
            let Some(picture) = slot.take() else {
                return Ok(false);
            };
            let picture = picture.map_err(|error| format!("It could not be drawn: {error:?}"))?;
            colors = picture.pixels().map(|pixel| pixel.0).collect();
            Ok(true)
        })?;
        match colors.len() {
            0 | 1 => Err("Everything on it has the same color".to_owned()),
            _ => Ok(()),
        }
    }
}
