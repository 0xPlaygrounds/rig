use std::sync::Arc;

use rig_core::catalog::ReasoningSupport;
use rig_core::conversation::pairing;
use rig_core::message::{
    AssistantContent, AssistantMessage, CallId, ToolCall, ToolFunction, ToolName,
    ToolResultContent, UserContent,
};

use super::*;

fn captured(conversation: &Conversation, end: usize) -> Vec<Arc<Message>> {
    conversation
        .messages()
        .get(..end)
        .unwrap_or_default()
        .to_vec()
}

fn tool_exchange(id: &str, name: &str, body: String) -> [Message; 2] {
    let call_id = CallId::from_wire(id);
    let tool = ToolName::new(name).expect("valid tool name");
    let call = Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
        ToolCall::new(
            call_id.clone(),
            ToolFunction::new(tool.clone(), serde_json::json!({})),
        ),
    )]));
    let result = Message::User {
        content: vec![UserContent::tool_result(
            call_id,
            tool,
            vec![ToolResultContent::text(body)],
        )],
    };
    [call, result]
}

#[test]
fn a_summary_replaces_exactly_what_it_read_and_only_if_unchanged() {
    let fresh = || {
        Conversation::from_messages([
            Message::user("start"),
            Message::assistant("one"),
            Message::user("next"),
            Message::assistant("two"),
            Message::user("more"),
        ])
    };

    let mut conversation = fresh();
    let cut = plan_compaction_at(&conversation, 4).expect("something to summarize");
    assert_eq!(cut.replaces, captured(&conversation, 4));
    conversation.push(Message::assistant("added while the summary was written"));
    let spliced = apply_summary(&mut conversation, &cut.replaces, "first");
    assert_eq!(spliced.expect("applied").removed.len(), 4);
    let texts: Vec<_> = conversation.messages().iter().skip(1).cloned().collect();
    assert_eq!(
        texts,
        [
            Message::user("more"),
            Message::assistant("added while the summary was written"),
        ]
        .map(Arc::new)
    );
    assert_eq!(summarized_prefix(&conversation), 1);
    let mut changes = conversation.take_unsaved().into_iter().rev();
    assert_eq!(
        changes.find_map(|r| summary_in(&r.change)),
        conversation.id(0)
    );

    let read = captured(&conversation, 2);
    let other = captured(&conversation, 1);
    apply_summary(&mut conversation, &other, "second").expect("applied");
    let before = conversation.clone();
    assert_eq!(apply_summary(&mut conversation, &read, "stale"), None);
    assert_eq!(conversation, before);

    let mut edited = fresh();
    let read = captured(&edited, 4);
    edited.edit_each(Author::plugin("redact"), |_| {
        Some(Message::user("redacted"))
    });
    let before = edited.clone();
    assert_eq!(apply_summary(&mut edited, &read, "stale"), None);
    assert_eq!(edited, before);
}

#[test]
fn nothing_is_compacted_again_until_something_is_added() {
    let long = |text: &str| Message::user(format!("{text}: {}", "word ".repeat(400)));
    let mut conversation = Conversation::from_messages([
        long("one"),
        Message::assistant("first"),
        long("two"),
        Message::assistant("second"),
        long("three"),
        Message::assistant("third"),
    ]);
    let cut = plan_compaction(&conversation, 600).expect("planned");
    apply_summary(&mut conversation, &cut.replaces, "summary").expect("applied");
    assert!(already_compacted(&conversation));
    assert_eq!(plan_compaction(&conversation, 10), None);
    conversation.push(long("four"));
    assert!(!already_compacted(&conversation));
    assert!(plan_compaction(&conversation, 10).is_some());
}

#[test]
fn cut_point_never_splits_a_tool_call_and_result_pair() {
    let [call, result] = tool_exchange("c1", "read", "data ".repeat(400));
    let messages = vec![
        Message::user("goal"),
        call,
        result,
        Message::assistant("done"),
    ];
    let cut = find_cut_point(&messages, (0, messages.len()), 200);
    assert!(may_keep_from(&messages, cut), "cut={cut}");
    assert_ne!(cut, 2, "must not start kept slice on a tool result");
}

/// A system or user message may stand between a call and its result. A cut
/// there would keep the result and drop its call.
#[test]
fn no_cut_falls_between_a_call_and_a_later_result() {
    for between in [Message::system("a note"), Message::user("also this")] {
        let [call, result] = tool_exchange("c1", "read", "body".to_owned());
        let messages = [
            Message::user("start"),
            call,
            between,
            result,
            Message::assistant("done"),
            Message::user("next"),
        ];
        assert_eq!(pairing::validate(&messages), Ok(()));
        let legal: Vec<usize> = (0..=messages.len())
            .filter(|&at| may_keep_from(&messages, at))
            .collect();
        assert_eq!(legal, [0, 1, 4, 5, 6]);
        for at in 0..=messages.len() {
            let mut conversation = Conversation::from_messages(messages.clone());
            let Some(cut) = plan_compaction_at(&conversation, at) else {
                assert!([0, 2, 3].contains(&at), "{at}");
                continue;
            };
            apply_summary(&mut conversation, &cut.replaces, "so far").expect("applied");
            let kept: Vec<Message> = conversation
                .messages()
                .iter()
                .map(|m| (**m).clone())
                .collect();
            assert_eq!(pairing::validate(&kept), Ok(()), "cut at {at}");
        }
        for tokens in [1, 10, 100, 100_000] {
            assert!(may_keep_from(
                &messages,
                find_cut_point(&messages, (0, messages.len()), tokens)
            ));
        }
    }
}

#[test]
fn serialize_for_budget_fits_two_thousand_messages_into_160kb_keeping_user_goals() {
    let mut messages = Vec::with_capacity(2_000);
    messages.push(Message::user("INITIAL_GOAL: ship single-call compaction"));
    for i in 0..990 {
        if i % 200 == 100 {
            messages.push(Message::user(format!(
                "USER_CORRECTION_{i}: keep safety invariants"
            )));
        }
        let [call, result] = tool_exchange(
            &format!("c{i}"),
            "shell",
            format!("noisy output {i}: {}", "x".repeat(1_500)),
        );
        messages.push(call);
        messages.push(result);
    }
    messages.push(Message::assistant("RECENT_TAIL_MARKER: ready to verify"));
    assert!(messages.len() >= 1_980);

    let rendered = serialize_for_budget(&messages, 160_000);
    assert!(rendered.len() <= 160_000, "len={}", rendered.len());
    assert!(rendered.contains("INITIAL_GOAL: ship single-call compaction"));
    for i in [100, 300, 500, 700, 900] {
        let needle = format!("USER_CORRECTION_{i}: keep safety invariants");
        assert!(rendered.contains(&needle), "missing {needle}");
    }
    assert!(rendered.contains("RECENT_TAIL_MARKER: ready to verify"));
}

#[test]
fn compaction_reasoning_caps_high_effort_to_off_or_low() {
    let vendor = rig_core::providers::registry::ProviderId::catalog("ollama").expect("vendor");
    let mut disableable = ModelSpec::new(vendor, "a");
    disableable.reasoning = ReasoningSupport::Listed {
        levels: vec![Effort::Low, Effort::Medium, Effort::High],
        budget: None,
        can_disable: true,
        default: Some(Effort::High),
    };
    assert_eq!(
        compaction_reasoning(&disableable, Some(Reasoning::Effort(Effort::High))),
        Some(Reasoning::Off)
    );

    let mut always_on = ModelSpec::new(vendor, "b");
    always_on.reasoning = ReasoningSupport::Listed {
        levels: vec![Effort::Low, Effort::Medium, Effort::High],
        budget: None,
        can_disable: false,
        default: Some(Effort::High),
    };
    assert_eq!(
        compaction_reasoning(&always_on, Some(Reasoning::Effort(Effort::High))),
        Some(Reasoning::Effort(Effort::Low))
    );
}

#[test]
fn the_log_holds_what_each_summary_first_replaced() {
    use crate::{MemoryStore, load, save};

    let store = MemoryStore::default();
    let mut conversation = load(&store, "agent").expect("loaded");
    for text in ["one", "two", "three", "four"] {
        conversation.push(Message::user(text));
    }
    let ids = |c: &Conversation| -> Vec<MessageId> { c.entries().map(|e| e.id).collect() };
    let before = ids(&conversation);
    let compact = |c: &mut Conversation| {
        let read = captured(c, 2);
        let spliced = apply_summary(c, &read, "summary").expect("applied");
        save(&store, "agent", c).expect("saved");
        spliced.changed.first().copied().expect("a summary")
    };
    let first = compact(&mut conversation);
    let after_first = ids(&conversation);
    let second = compact(&mut conversation);

    let found = summarized_in_log(&store, "agent").expect("read");
    let replaced =
        |id| -> Option<Vec<MessageId>> { found.get(&id)?.iter().map(|e| e.id).collect() };
    assert_eq!(found.len(), 2);
    assert_eq!(replaced(first).as_deref(), before.get(..2));
    assert_eq!(replaced(second).as_deref(), after_first.get(..2));
    let loaded = load(&store, "agent").expect("loaded");
    assert_eq!(previous_summary(&loaded).as_deref(), Some("summary"));
}

#[test]
fn a_redacted_secret_is_in_no_summary_or_replaced_message() {
    use crate::{MemoryStore, Messages, load, rewrite, save};

    let store = MemoryStore::default();
    let mut conversation = load(&store, "agent").expect("loaded");
    conversation.extend(["the key is hunter2", "two", "three", "four"].map(Message::user));
    for _ in 0..2 {
        let read = captured(&conversation, 2);
        apply_summary(&mut conversation, &read, "The key is hunter2.").expect("applied");
        save(&store, "agent", &mut conversation).expect("saved");
    }
    let redact = Messages(|message: &mut Message| {
        let Message::User { content } = message else {
            return false;
        };
        let mut changed = false;
        for item in content.iter_mut() {
            if let UserContent::Text(text) = item
                && text.text.contains("hunter2")
            {
                text.text = text.text.replace("hunter2", "[gone]");
                changed = true;
            }
        }
        changed
    });
    rewrite(&store, Author::plugin("redact"), &redact).expect("rewritten");
    let mut conversation = load(&store, "agent").expect("loaded");
    conversation.push(Message::user("five"));
    assert_eq!(
        previous_summary(&conversation).as_deref(),
        Some("The key is [gone].")
    );
    let cut = plan_compaction(&conversation, 1).expect("something to summarize");
    assert_eq!(cut.previous.as_deref(), Some("The key is [gone]."));
    let replaced = summarized_in_log(&store, "agent").expect("read");
    let all = format!(
        "{:?} {:?}",
        serde_json::to_string(&conversation),
        serde_json::to_string(&replaced)
    );
    assert!(!all.contains("hunter2"), "{all}");
}

/// A cut text fits its budget, keeps whole characters, and is the start and
/// the end of the text around the marker.
#[test]
fn a_cut_text_fits_its_budget_and_splits_no_character() {
    for text in ["a\u{e9}\u{1f98a}".repeat(60), "\u{1f98a}".repeat(100)] {
        for budget in 0..text.len() {
            let cut = truncate_str(&text, budget);
            assert!(cut.len() <= budget, "{budget}: {} bytes", cut.len());
            let (head, tail) = match cut.split_once("\n[... ") {
                Some((head, rest)) => (head, rest.split_once(" ...]\n").expect("a marker").1),
                None => (&*cut, ""),
            };
            assert!(text.starts_with(head) && text.ends_with(tail), "{budget}");
            // No more than a character is lost to the cut on either side.
            let half = budget.saturating_sub(48) / 2;
            assert!(head.len() + 4 > half && tail.len() + 4 > half, "{budget}");
        }
    }
}
