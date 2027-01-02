use serde_json::json;

use crate::wire::{Action, Message};

#[test]
fn a_page_may_ask_for_nothing_else() {
    let read = |value| serde_json::from_value::<Action>(value).ok();
    let prompt = read(json!({"t": "prompt", "agent": "a", "text": "hi"}));
    assert!(matches!(prompt, Some(Action::Prompt { .. })));
    assert_eq!(read(json!({"t": "shell", "command": "ls"})), None);
    assert_eq!(read(json!({"t": "show", "agent": "a", "as": "root"})), None);
    assert_eq!(read(json!({"t": "stop"})), None);
}

#[test]
fn the_shipped_page_hears_every_message() {
    let page = include_str!("../ui/app.js");
    for message in [
        Message::Hello {
            draft: String::new(),
        },
        Message::Agents {
            shown: None,
            agents: Vec::new(),
        },
        Message::Items {
            agent: String::new(),
            at: 0,
            items: Vec::new(),
        },
        Message::Live {
            fresh: true,
            thought: String::new(),
            text: String::new(),
            tools: Vec::new(),
        },
        Message::Notice {
            level: crate::wire::Level::Info,
            text: String::new(),
        },
    ] {
        let name = serde_json::to_value(message).unwrap_or_default();
        let name = name.get("t").and_then(|name| name.as_str()).unwrap_or("?");
        assert!(page.contains(&format!("\n  {name}(")), "{name}");
    }
}
