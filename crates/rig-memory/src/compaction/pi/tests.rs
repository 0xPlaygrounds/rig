use rig_core::message::{AssistantMessage, CallId, ToolCall, ToolFunction, ToolName};

use super::*;
use crate::SummaryState;

fn call(id: &str, tool: &str, path: &str) -> Message {
    Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
        ToolCall::new(
            CallId::from_wire(id),
            ToolFunction::new(
                ToolName::new(tool).expect("tool name"),
                serde_json::json!({ "path": path }),
            ),
        ),
    )]))
}

fn result(id: &str, output: &str) -> Message {
    Message::tool_result(
        CallId::from_wire(id),
        ToolName::new("read").expect("tool name"),
        output,
    )
}

/// What a compaction of `conversation` keeping `keep` tokens summarizes right after an earlier
/// one, which [`prepare_compaction`] plans nothing for.
fn cut_again(conversation: &Conversation, keep: u64) -> Option<CompactionPreparation> {
    let messages = conversation.messages();
    let range = (summarized_prefix(conversation), messages.len());
    prepare_compaction_at(conversation, find_cut_point(messages, range, keep, false))
}

/// Whether keeping from `cut` keeps a result whose call it summarizes.
fn orphans(messages: &[Arc<Message>], cut: usize) -> bool {
    let kept = messages.get(cut..).unwrap_or_default();
    let summarized = messages.get(..cut).unwrap_or_default();
    kept.iter().any(|message| {
        message.results().any(|result| {
            summarized.iter().any(|older| match &**older {
                Message::Assistant(reply) => reply.tool_calls().any(|call| call.id == result.call),
                _ => false,
            })
        })
    })
}

/// A history of `turns` turns drawn from `seed`: each a user message, then replies and tool
/// exchanges of random sizes, some with a system message between a call and its result, and
/// some ending with a large result.
fn history(seed: u64, turns: usize) -> Vec<Arc<Message>> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut next = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let mut messages = Vec::new();
    for turn in 0..turns {
        messages.push(Message::user(format!("question {turn}")));
        for step in 0..next(5) {
            let id = format!("{turn}-{step}");
            messages.push(call(&id, "read", &format!("{id}.rs")));
            if next(3) == 0 {
                messages.push(Message::system("keep going"));
            }
            let size = usize::try_from(next(20_000)).unwrap_or(0);
            messages.push(result(&id, &"x".repeat(size)));
        }
        if turn + 1 < turns || next(2) == 0 {
            let size = usize::try_from(next(4_000)).unwrap_or(0);
            messages.push(Message::assistant("y".repeat(size)));
        }
    }
    messages.into_iter().map(Arc::new).collect()
}

/// Over generated histories and budgets, the cut never keeps a tool result without its call, and
/// a split turn names a turn start before it.
#[test]
fn the_cut_never_separates_a_call_from_its_result() {
    for seed in 0..200 {
        let messages = history(seed, 1 + usize::try_from(seed % 7).unwrap_or(0));
        for keep in [1, 500, 5_000, 20_000, 1_000_000] {
            for overflowed in [false, true] {
                let cut = find_cut_point(&messages, (0, messages.len()), keep, overflowed);
                let at = format!("seed {seed}, keep {keep}, overflowed {overflowed}: {cut:?}");
                assert!(!orphans(&messages, cut), "{at}");
                if let Some(start) = split_turn_start(&messages, 0, cut) {
                    assert!(start < cut, "{at}");
                    let starts = messages
                        .get(start)
                        .is_some_and(|message| is_turn_start(message));
                    assert!(starts, "{at}");
                }
            }
        }
    }
}

/// After an overflow, a last message over the budget alone is summarized as the turn's earlier
/// part rather than sent again.
#[test]
fn an_oversized_last_message_is_summarized_after_an_overflow() {
    let messages = [
        Message::user("first"),
        Message::assistant("done"),
        Message::user("x".repeat(4_000)),
    ]
    .map(Arc::new);
    let range = (0, messages.len());
    assert_eq!(find_cut_point(&messages, range, 100, false), 2);
    assert_eq!(split_turn_start(&messages, 0, 2), None);
    assert_eq!(find_cut_point(&messages, range, 100, true), 3);
    assert_eq!(split_turn_start(&messages, 0, 3), Some(2));
}

/// Every index a plugin may cut at, over generated histories with and without an earlier
/// summary, is refused or summarizes exactly the messages before it, each once, and keeps no
/// tool result without its call; the summary then goes in only at such an index.
#[test]
fn every_custom_cut_is_refused_or_keeps_calls_with_their_results() {
    for seed in 0..60 {
        let messages = history(seed, 1 + usize::try_from(seed % 5).unwrap_or(0));
        let mut conversation = Conversation::from_messages(messages.iter().cloned());
        let state = SummaryState::default();
        if seed % 2 == 0 {
            let read = conversation.messages()[..1].to_vec();
            crate::apply_summary(&mut conversation, &read, &state).expect("applied");
        }
        let start = summarized_prefix(&conversation);
        let messages = conversation.messages().to_vec();
        let empty = crate::apply_summary(&mut conversation.clone(), &[], &state);
        assert_eq!(empty, None);
        for cut in 0..messages.len() + 3 {
            let at = format!("seed {seed}, cut {cut}");
            let read = messages.get(..cut.min(messages.len())).unwrap_or_default();
            let applied = crate::apply_summary(&mut conversation.clone(), read, &state);
            let Some(prepared) = prepare_compaction_at(&conversation, cut) else {
                let fine = cut > start && cut <= messages.len() && !orphans(&messages, cut);
                assert!(!fine, "{at}: refused");
                assert!(applied.is_none() || !orphans(&messages, cut), "{at}");
                continue;
            };
            assert!(!orphans(&messages, cut), "{at}");
            assert!(applied.is_some(), "{at}");
            assert_eq!(Some(&*prepared.replaces), messages.get(..cut), "{at}");
            let summarized = prepared.to_summarize.iter().chain(&prepared.turn_prefix);
            let summarized: Vec<_> = summarized.cloned().collect();
            assert_eq!(Some(&*summarized), messages.get(start..cut), "{at}");
        }
    }
}

/// Tokens are counted in UTF-16 code units, each tool result rounded apart, and a long result is
/// cut at 2000 units without splitting a character.
#[test]
fn counting_and_cutting_go_by_utf16_units() {
    let emoji = "😀".repeat(1_500);
    assert_eq!(estimate_message_tokens(&Message::user(emoji.as_str())), 750);
    let mut two = result("1", "a");
    if let (Message::User { content }, Message::User { content: more }) =
        (&mut two, result("2", "b"))
    {
        content.extend(more);
    }
    assert_eq!(estimate_message_tokens(&two), 2);
    let odd = format!("a{emoji}z");
    let cut = serialize_conversation(&[result("1", &odd)]);
    assert!(cut.contains("[Tool result]: a") && cut.ends_with('z'));
    assert!(cut.contains("1004 characters truncated"), "{cut}");
    assert!(cut.matches('😀').count() * 2 + 2 <= TOOL_RESULT_MAX_CHARS);
}

/// Text parts of a user message or a tool result are joined with nothing between them, as pi
/// serializes them; results come before the user's text.
#[test]
fn serialized_text_parts_are_joined_as_pi_joins_them() {
    let mut message = result("1", "abc");
    if let Message::User { content } = &mut message {
        content.push(UserContent::text("de"));
        content.push(UserContent::text("f"));
    }
    let text = serialize_conversation(&[message]);
    assert_eq!(text, "[Tool result]: abc\n\n[User]: def");
}

/// The files of earlier compactions and of the summarized calls are listed, a changed file only
/// as changed, an empty path not at all, and the previous summary goes as it was.
#[test]
fn file_lists_carry_across_compactions() {
    let mut conversation = Conversation::from_messages([
        Message::user("before"),
        Message::user("start"),
        call("1", "read", "a.rs"),
        result("1", "a"),
        call("2", "edit", "b.rs"),
        result("2", "ok"),
        call("3", "read", ""),
        result("3", "nothing"),
        Message::assistant("done"),
        Message::user("again"),
        Message::assistant("x".repeat(400)),
    ]);
    let previous = SummaryState {
        summary: "earlier".to_owned(),
        read_files: vec!["b.rs".to_owned(), "old.rs".to_owned()],
        modified_files: Vec::new(),
    };
    let read = conversation.messages()[..1].to_vec();
    crate::apply_summary(&mut conversation, &read, &previous).expect("applied");
    let prepared = cut_again(&conversation, 10).expect("something to summarize");
    let sent = prepared.previous.and_then(|it| it.previous_summary());
    let lists = "earlier\n\n<read-files>\nb.rs\nold.rs\n</read-files>";
    assert_eq!(sent.as_deref(), Some(lists));
    assert_eq!(prepared.files.read_files, ["a.rs", "old.rs"]);
    assert_eq!(prepared.files.modified_files, ["b.rs"]);
}

/// A reply that failed, was cut at the output limit or called a tool is no summary; a whole one
/// joins its text parts with newlines.
#[test]
fn a_failed_or_cut_summary_is_refused() {
    use rig_core::completion::{FinishReason, Usage};
    let reply = |finish| {
        let text = vec![
            AssistantContent::text("## Goal"),
            AssistantContent::text("- ship it"),
        ];
        let origin = rig_core::message::Origin::new("test.api", "mock", "");
        let reply = CompletionResponse::new(text, Usage::default(), origin, serde_json::json!({}));
        reply.with_finish_reason(finish)
    };
    let label = "Summarization";
    let whole = summary_text(&reply(FinishReason::Stop), label);
    assert_eq!(whole, Ok("## Goal\n- ship it".to_owned()));
    let cut = summary_text(&reply(FinishReason::Length), label);
    assert_eq!(cut, Err(SummaryFailure::Truncated(label)));
    let filtered = summary_text(&reply(FinishReason::ContentFilter), label);
    assert_eq!(
        filtered.map_err(|why| why.to_string()),
        Err("Summarization failed: Provider finish_reason: content_filter".to_owned())
    );
}

/// A summary request writes no prompt cache, carries the reasoning effort when the model takes
/// one, and asks for no more output than pi's clamp leaves.
#[test]
fn a_summary_request_fits_its_output_and_writes_no_cache() {
    let vendor = rig_core::providers::registry::ProviderId::catalog("anthropic").expect("a vendor");
    let spec = rig_core::catalog::ModelSpec::new(vendor, "test")
        .with_context_window(40_000)
        .with_max_output_tokens(32_000)
        .with_reasoning(rig_core::catalog::ReasoningSupport::Unknown { default: None });
    let effort = Reasoning::Effort(rig_core::completion::Effort::Low);
    let messages = [Message::user("x".repeat(80_000))];
    let request =
        summary_request(&messages, (None, ""), &spec, Some(effort), None).expect("a request");
    // The test spec lists no prompt cache, so no cache option is sent at all.
    assert_eq!(request.options.cache, None);
    assert_eq!(request.options.reasoning, Some(effort));
    // About 23k tokens read, at pi-ai's 3.5 characters a token, leaves less than the output limit
    // in the 40k window.
    let asked = request.max_tokens.unwrap_or(0);
    assert!((12_000..13_500).contains(&asked), "{asked}");
    let default_effort = summary_request(&messages, (None, ""), &spec, None, None);
    assert_eq!(default_effort.ok().and_then(|r| r.max_tokens), Some(asked));
    let spec = spec.with_reasoning(rig_core::catalog::ReasoningSupport::None);
    let ordinary = summary_request(&messages, (None, ""), &spec, None, None);
    assert_eq!(
        ordinary.ok().and_then(|r| r.max_tokens),
        Some(MIN_SUMMARY_OUTPUT)
    );
    let prefix = turn_prefix_request(&messages, "", &spec, None, None);
    assert_eq!(
        prefix.ok().and_then(|r| r.max_tokens),
        Some(MIN_SUMMARY_OUTPUT)
    );
    // 40000 - 30000 - 4500 leaves under 32768, so only the fixed 4096 margin is kept.
    assert_eq!(clamp_max_tokens(&spec, 30_000, 32_000), 5_904);
    assert_eq!(clamp_max_tokens(&spec, 1_000, 8_000), 8_000);
}

/// A saved checkpoint with no text is still the previous one, as pi keeps the empty string: with
/// file lists it is sent in `<previous-summary>`; a split turn's history is that empty summary,
/// without the lists, not "No prior history.".
#[test]
fn a_blank_checkpoint_is_still_the_previous_one() {
    let with_files = SummaryState {
        summary: String::new(),
        read_files: vec!["a.rs".to_owned()],
        modified_files: Vec::new(),
    };
    for state in [with_files.clone(), SummaryState::default()] {
        let mut conversation = Conversation::from_messages([
            Message::user("start"),
            Message::assistant("done"),
            Message::user("next"),
            Message::assistant("x".repeat(400)),
        ]);
        let read = conversation
            .messages()
            .get(..2)
            .unwrap_or_default()
            .to_vec();
        crate::apply_summary(&mut conversation, &read, &state).expect("applied");
        let prepared = cut_again(&conversation, 10).expect("something to summarize");
        assert_eq!(prepared.previous.as_ref(), Some(&state));
        assert_eq!(no_history(prepared.previous.as_ref()), "");
    }
    assert_eq!(no_history(None), "No prior history.");
    let spec = rig_core::providers::registry::ProviderId::catalog("ollama")
        .map(|vendor| rig_core::catalog::ModelSpec::new(vendor, "test"))
        .expect("a vendor");
    let request = summary_request(
        &[Message::user("more")],
        (Some(&with_files), ""),
        &spec,
        None,
        None,
    )
    .expect("a request");
    let text = serde_json::to_string(&request.chat_history).unwrap_or_default();
    assert!(
        text.contains("<previous-summary>") && text.contains("a.rs"),
        "{text}"
    );
}

/// However often a turn is split, and though the model copies the previous summary's file lists
/// into each history summary, the summary's entry holds each list once, at its end, and reads
/// back as the state that went in.
#[test]
fn repeated_split_summaries_hold_one_block_of_file_lists() {
    let mut conversation = Conversation::from_messages([Message::user("start")]);
    for round in 0..4 {
        let id = format!("{round}");
        conversation.extend([
            Message::user("a question"),
            Message::user("a task"),
            call(&id, "read", &format!("{round}.rs")),
            result(&id, "text"),
            Message::assistant("x".repeat(400)),
        ]);
        let cut = conversation.messages().len() - 1;
        let prepared = prepare_compaction_at(&conversation, cut).expect("a split turn");
        assert!(!prepared.turn_prefix.is_empty(), "round {round}");
        let previous = prepared.previous.as_ref();
        let echoed = previous.and_then(SummaryState::previous_summary);
        let echoed = format!("see <read-files> below\n\n{}", echoed.unwrap_or_default());
        let first = prepared.to_summarize.is_empty();
        let history = if first { no_history(previous) } else { echoed };
        let state = SummaryState {
            summary: merge_split_turn(&history, "the turn so far"),
            read_files: prepared.files.read_files,
            modified_files: Vec::new(),
        };
        crate::apply_summary(&mut conversation, &prepared.replaces, &state).expect("applied");
        let text = conversation.messages().first().and_then(|it| it.rag_text());
        assert_eq!(
            text.unwrap_or_default().matches("\n<read-files>\n").count(),
            1
        );
        assert_eq!(crate::summary_state(&conversation), state, "round {round}");
        assert_eq!(state.read_files.len(), round + 1);
    }
}

/// The output limit is fitted by pi-ai's estimate of the request at 3.5 characters a token, each
/// tool result apart, or the reported tokens plus an estimate of what follows them.
#[test]
fn the_output_clamp_counts_the_request_as_pi_ai_does() {
    let messages = [
        Message::user("x".repeat(3_500)),
        result("1", &"y".repeat(7)),
        Message::assistant("z".repeat(35)),
    ];
    assert_eq!(
        request_tokens((None, None), &messages, None),
        1_000 + 2 + 10
    );
    let system = "s".repeat(350);
    assert_eq!(
        request_tokens((Some(system.as_str()), Some("[{}]")), &messages, None),
        1_012 + 100 + 2
    );
    assert_eq!(
        request_tokens((None, None), &messages, Some((5_000, 1))),
        5_010
    );
}

/// A spec of `window` tokens writing at most `output`, when known.
fn sized(window: u32, output: Option<u32>) -> Option<ModelSpec> {
    let vendor = rig_core::providers::registry::ProviderId::catalog("anthropic")?;
    let spec = ModelSpec::new(vendor, "test").with_context_window(window);
    Some(match output {
        Some(output) => spec.with_max_output_tokens(output),
        None => spec,
    })
}

/// The summary input budget leaves pi's clamp at least [`MIN_SUMMARY_OUTPUT`] (or the whole
/// output limit, when lower) and never its floor of one token, shrinks as the overhead grows,
/// never overflows, and is unknown only with the window.
#[test]
fn the_summary_input_budget_leaves_room_for_the_summary() {
    for window in [5_000, 17_000, 40_000, 200_000, 1_000_000, u32::MAX] {
        for output in [None, Some(2_000), Some(32_000), Some(u32::MAX)] {
            let spec = sized(window, output);
            assert!(spec.is_some(), "the catalog lists the vendor");
            let Some(spec) = spec else {
                return;
            };
            let mut last = u64::MAX;
            for overhead in [0, 700, 20_000, u64::MAX] {
                let budget = summary_input_budget(&spec, overhead);
                assert!(budget.is_some(), "{window} {output:?}");
                let budget = budget.unwrap_or(0);
                assert!(budget <= last, "{window} {output:?} {overhead}");
                last = budget;
                if budget == 0 {
                    continue;
                }
                let input = budget.saturating_add(overhead);
                let most = spec.output_limit().map_or(MIN_SUMMARY_OUTPUT, u64::from);
                let fitted = clamp_max_tokens(&spec, input, most);
                assert!(
                    fitted >= MIN_SUMMARY_OUTPUT.min(most) && fitted > 1,
                    "{window} {output:?} {overhead}: {fitted}"
                );
            }
        }
    }
    let vendor = rig_core::providers::registry::ProviderId::catalog("anthropic");
    let unknown = vendor.map(|vendor| ModelSpec::new(vendor, "test"));
    assert!(unknown.is_some_and(|spec| summary_input_budget(&spec, 0).is_none()));
    // With no window but a known input limit, the limit bounds the input.
    let limited = unknown_window_with_input_limit(50_000);
    assert_eq!(
        limited.and_then(|spec| summary_input_budget(&spec, 700)),
        Some(49_300)
    );
}

/// A spec whose window is not known but whose input limit is `limit`.
fn unknown_window_with_input_limit(limit: u32) -> Option<ModelSpec> {
    let vendor = rig_core::providers::registry::ProviderId::catalog("anthropic")?;
    Some(ModelSpec::new(vendor, "test").with_max_input_tokens(limit))
}

/// A long part is cut while short ones stay whole: the cut leaves every part within a common
/// length, never a short part replaced by a note longer than it.
#[test]
fn serialize_bounded_cuts_long_parts_and_keeps_short_ones_whole() {
    // Ten parts of 40 characters and one of 1000.
    let short = |at: usize| Message::user(format!("short {at:02} {}", "s".repeat(23)));
    let mut messages: Vec<Message> = (0..10).map(short).collect();
    let long = format!("LONG-HEAD {} LONG-TAIL", "l".repeat(972));
    messages.push(Message::user(long));
    let budget = 143;
    let text = serialize_bounded(&messages, budget);
    assert!(provider_tokens(chars(&text)) <= budget, "{text}");
    for at in 0..10 {
        let whole = serialize_conversation(&[short(at)]);
        assert!(text.contains(&whole), "{at}: {text}");
    }
    assert!(
        text.contains("LONG-HEAD") && text.contains("LONG-TAIL"),
        "{text}"
    );
    assert!(text.contains("characters truncated"), "{text}");
}

/// Parts too many for even their notes are cut as one text, keeping the real head and tail of
/// the conversation rather than notes.
#[test]
fn serialize_bounded_cuts_too_many_parts_as_one_text() {
    let messages: Vec<Message> = (0..100)
        .map(|at| Message::user(format!("message {at:03}")))
        .collect();
    let budget = 100;
    let text = serialize_bounded(&messages, budget);
    assert!(provider_tokens(chars(&text)) <= budget, "{text}");
    assert!(text.starts_with("[User]: message 000"), "{text}");
    assert!(text.ends_with("[User]: message 099"), "{text}");

    // At a budget that equals the truncation note length (11 tokens = 38 UTF-16 units on a
    // 10,000-char message), keep real transcript text rather than a marker-only string.
    let giant = vec![Message::user("a".repeat(10_000))];
    let tiny = serialize_bounded(&giant, 11);
    assert!(provider_tokens(chars(&tiny)) <= 11, "{tiny}");
    assert!(tiny.contains("aaaa"), "expected real content, got: {tiny}");
}

/// Messages with nothing to serialize before one over the budget join its chunk, so no chunk
/// serializes to nothing.
#[test]
fn fit_prefix_keeps_leading_empty_messages_with_the_next() {
    let image = Message::User {
        content: vec![UserContent::image_base64(
            "cG5n",
            Some(rig_core::message::ImageMediaType::PNG),
            None,
        )],
    };
    let messages = [
        Message::system(""),
        image,
        Message::user("x".repeat(10_000)),
        Message::user("after"),
    ];
    assert_eq!(fit_prefix(&messages, 100), 3);
    let chunk = messages.get(..3).unwrap_or_default();
    assert!(!serialize_bounded(chunk, 100).is_empty());
}

/// After an overflow, a trailing tool exchange over the budget is summarized whole, as the turn's
/// earlier part, rather than kept and sent again.
#[test]
fn an_oversized_trailing_tool_exchange_is_summarized_after_an_overflow() {
    let messages = [
        Message::user("first"),
        Message::assistant("done"),
        Message::user("read it"),
        call("1", "read", "big.rs"),
        result("1", &"x".repeat(40_000)),
    ]
    .map(Arc::new);
    let range = (0, messages.len());
    assert_eq!(find_cut_point(&messages, range, 100, false), 3);
    assert_eq!(find_cut_point(&messages, range, 100, true), 5);
    assert_eq!(split_turn_start(&messages, 0, 5), Some(2));
}

/// Chunks taken by [`fit_prefix`] from a history over the budget each serialize within it and
/// together hold every message once; a history that fits serializes as it is.
#[test]
fn fit_prefix_chunks_a_history_within_the_budget() {
    let messages: Vec<Message> = (0..40)
        .map(|turn| Message::user(format!("turn {turn}: {}", "word ".repeat(200))))
        .collect();
    let budget = 1_000;
    let mut rest = messages.as_slice();
    let mut chunks = 0;
    let mut seen = 0;
    while !rest.is_empty() {
        let take = fit_prefix(rest, budget);
        assert!(take >= 1);
        let (chunk, after) = rest.split_at_checked(take).unwrap_or((rest, &[]));
        let text = serialize_conversation(chunk);
        assert!(provider_tokens(chars(&text)) <= budget, "{chunks}");
        assert_eq!(serialize_bounded(chunk, budget), text);
        seen += chunk.len();
        chunks += 1;
        rest = after;
    }
    assert_eq!(seen, messages.len());
    assert!(chunks >= 3, "{chunks}");
    assert_eq!(fit_prefix(&[] as &[Message], budget), 0);
}

/// One message over the budget is a chunk of its own, cut to its head and tail at character
/// boundaries (multi-byte and two-unit characters included) so the whole fits the budget; its
/// summary request still leaves the reply its room, and the compaction lists the files of every
/// message it replaces, the cut one's too.
#[test]
fn a_giant_message_is_cut_to_head_and_tail_and_keeps_its_files() {
    let giant = format!("HEAD-CANARY {} TAIL-CANARY", "é🚀ab".repeat(200_000));
    let messages = [
        call("1", "read", "src/lib.rs"),
        result("1", "pub fn parse() {}"),
        Message::assistant(giant.clone()),
        Message::user("small"),
    ];
    assert_eq!(fit_prefix(messages.get(2..).unwrap_or_default(), 500), 1);
    for budget in (0..=11).chain([500, 5_000]) {
        let text = serialize_bounded(&messages, budget);
        assert!(
            provider_tokens(chars(&text)) <= budget,
            "{budget}: {}",
            chars(&text)
        );
        assert_eq!(text.is_empty(), budget == 0, "{budget}");
        if budget >= 500 {
            assert!(
                text.starts_with("[Assistant tool calls]: read("),
                "{budget}"
            );
            assert!(text.contains("HEAD-CANARY") && text.contains("TAIL-CANARY"));
            assert!(text.contains("characters truncated"), "{budget}");
            assert!(text.ends_with("[User]: small"), "{budget}");
        }
    }

    let spec = sized(40_000, Some(32_000));
    assert!(spec.is_some(), "the catalog lists the vendor");
    let Some(spec) = spec else {
        return;
    };
    let request = summary_request(&messages, (None, ""), &spec, None, None);
    let asked = request.ok().and_then(|request| request.max_tokens);
    assert!(
        asked.is_some_and(|asked| asked >= MIN_SUMMARY_OUTPUT),
        "{asked:?}"
    );
    let prefix = turn_prefix_request(&messages, "", &spec, None, Some(100));
    let sent =
        prefix.map(|request| serde_json::to_string(&request.chat_history).unwrap_or_default());
    assert!(sent.is_ok_and(|sent| sent.len() < 20_000));

    let mut conversation = Conversation::from_messages(messages);
    conversation.extend([Message::assistant("done")]);
    let prepared = prepare_compaction_at(&conversation, 4);
    let files = prepared.map(|prepared| prepared.files.read_files);
    assert_eq!(files, Some(vec!["src/lib.rs".to_owned()]));
}

#[test]
fn fast_chars_and_json_utf16_len_match_reference() {
    let controls: String = (0u8..=0x1F).map(char::from).collect();
    for sample in [
        "",
        "plain ascii 1234",
        "café € 中文",
        "rocket 🚀 and gothic 𐐷",
        &controls,
        "\"quote\"\\slash\n\r\t",
    ] {
        assert_eq!(
            super::chars(sample),
            sample.encode_utf16().count() as u64,
            "chars mismatch for {sample:?}"
        );
    }

    let value = serde_json::json!({
        "null": null,
        "yes": true,
        "no": false,
        "int": -987654321,
        "float": 12.345,
        "controls": controls,
        "unicode": "café 🚀 𐐷 \"quote\" \\slash\n\t",
        "nested": [1, "a\x00b", {"k\"1": [true, false, {}]}],
        "empty_obj": {},
        "empty_arr": [],
    });
    let expected = serde_json::to_string(&value)
        .expect("serialize")
        .encode_utf16()
        .count() as u64;
    assert_eq!(super::json_utf16_len(&value), expected);
}
