use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use futures::{StreamExt, stream};
use rig_agent::prelude::*;
use rig_core::{
    completion::{CompletionRequest, FinishReason, Usage},
    driver::{Exchange, Opened, Opening, Transport},
    test_utils::{MockFrame, MockScript, MockStreamEvent as Event, MockTurn},
    tool::DynamicTool,
};
use serde_json::json;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Decision {
    code: u32,
}

#[tokio::test]
async fn direct_answers_are_lazy_independent_and_keep_the_receipt() -> Result<()> {
    let usage = Usage::new().total_tokens(13);
    let first = MockTurn::text(" answer ")
        .with_response_id("reply")
        .with_provider_request_id("request")
        .with_finish_reason(FinishReason::Stop)
        .with_usage(usage);
    let raw = first.raw()?;
    let model = Model::from_turns([
        first,
        MockTurn::text("truncated").with_finish_reason(FinishReason::Length),
        MockTurn::text("filtered").with_finish_reason(FinishReason::ContentFilter),
        MockTurn::text("   "),
        MockTurn::tool_call("call", "forbidden", json!({})),
        MockTurn::text(r#"{"code":7}"#),
    ]);
    drop(model.ask("never"));
    ensure!(model.request_count() == 0);
    let answer = model.ask("plain").await?;
    ensure!(answer.output == " answer " && answer.usage == usage);
    let call = answer.completion_calls.first().context("missing call")?;
    ensure!(call.identity.response_id.as_deref() == Some("reply"));
    ensure!(call.identity.provider_request_id.as_deref() == Some("request"));
    ensure!(call.raw == raw && call.finish_reason == Some(FinishReason::Stop));
    let shared = model.clone().erase();
    for prompt in ["length", "filter", "blank", "tool"] {
        ensure!(shared.ask(prompt).await.is_err());
    }
    let decision = shared.extract::<Decision>("typed").await?;
    ensure!(decision.output.code == 7);
    let requests = model.requests();
    ensure!(requests.len() == 6);
    for (index, request) in requests.iter().enumerate() {
        ensure!(request.chat_history.len() == 1 && request.tools.is_empty());
        ensure!(request.output_schema.is_some() == (index == 5));
    }
    Ok(())
}

#[tokio::test]
async fn switching_moves_history_not_tool_grants_or_schema() -> Result<()> {
    let direct = Model::from_turns([
        MockTurn::text("start"),
        MockTurn::text(r#"{"code":"invalid"}"#),
        MockTurn::text(r#"{"code":9}"#),
    ]);
    let delegated = Model::from_turns([
        MockTurn::tool_call("id", "lookup", json!({"code": 3})),
        MockTurn::text("found"),
    ]);
    let lookup = DynamicTool::typed("lookup", "Look up a code", |d: Decision| async move {
        Ok(d.code)
    })?;
    let agent = delegated.clone().with_tool(lookup).max_turns(2).build();
    let mut chat = direct.clone().chat();
    chat.prompt("first").await?;
    let first = chat.history.first().context("first prompt")?.clone();
    let mut chat = chat.delegate(agent);
    let receipt = chat.prompt("lookup").await?;
    ensure!(receipt.completion_calls.len() == 2 && chat.history.len() == 6);
    let mut chat = chat.on(direct.clone().erase());
    ensure!(matches!(
        chat.prompt_typed::<Decision>("reject").await,
        Err(StructuredOutputError::Prompt(
            PromptError::OutputSchemaMismatch { .. }
        ))
    ));
    ensure!(chat.history.len() == 6 && direct.request_count() == 2);
    let decision = chat.prompt_typed::<Decision>("retry").await?;
    ensure!(decision.output.code == 9);
    let requests = direct.requests();
    let last = requests.last().context("retry request")?;
    ensure!(last.output_schema.is_some() && last.tools.is_empty());
    ensure!(last.chat_history.len() == 7);
    ensure!(last.chat_history.last().map(AsRef::as_ref) == Some(&Message::user("retry")));
    let streamed = Model::from_stream_turns([
        vec![Event::text("prefix"), Event::error("offline")],
        vec![
            Event::RequestId("stream".into()),
            Event::text("é"),
            Event::text("é"),
            Event::final_response_with_total_tokens(5),
        ],
    ]);
    let mut chat = chat.on(streamed.clone());
    let mut seen = Vec::new();
    ensure!(
        chat.stream_text("failed", |s| seen.push(s.to_owned()))
            .await
            .is_err()
    );
    ensure!(chat.history.len() == 8);
    let answer = chat
        .stream_text("last", |s| seen.push(s.to_owned()))
        .await?;
    ensure!(seen == ["prefix", "é", "é"] && answer.output == "éé");
    ensure!(answer.usage.total_tokens == Some(5));
    ensure!(
        answer
            .completion_calls
            .first()
            .context("stream call")?
            .identity
            .provider_request_id
            .as_deref()
            == Some("stream")
    );
    let requests = streamed.requests();
    let sent = requests.last().context("last stream request")?;
    ensure!(sent.tools.is_empty() && sent.output_schema.is_none() && sent.chat_history.len() == 9);
    ensure!(Arc::ptr_eq(
        &first,
        chat.history.first().context("shared history")?
    ));
    ensure!(chat.into_messages().len() == 10);
    Ok(())
}

#[derive(Clone)]
struct HoldsTail;

impl Transport<MockScript> for HoldsTail {
    fn send(&self, _: CompletionRequest, _: Exchange) -> Opening<MockFrame> {
        let prefix = stream::iter([Ok(MockFrame::Event(Event::text("visible")))]);
        Opening::ready(Opened::new(prefix.chain(stream::pending())))
    }
}

#[tokio::test]
async fn dropping_a_live_direct_stream_commits_neither_side() -> Result<()> {
    let mut chat = Model::new(MockScript::default(), HoldsTail).chat();
    let gate = tokio::sync::Notify::new();
    tokio::select! {
        _ = gate.notified() => {},
        _ = chat.stream_text("interrupt", |_| gate.notify_one()) => anyhow::bail!("stream completed without a terminal"),
        _ = tokio::time::sleep(std::time::Duration::from_secs(5)) => anyhow::bail!("display blocked on the tail"),
    }
    ensure!(chat.history.is_empty());
    let next = Model::text("answer");
    chat.on(next.clone()).prompt("next").await?;
    let requests = next.requests();
    let sent = requests.first().context("new request")?;
    ensure!(
        sent.chat_history
            .iter()
            .map(AsRef::as_ref)
            .eq([&Message::user("next")])
    );
    Ok(())
}
