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

#[tokio::test]
async fn driving_a_run_needs_no_executor_or_repeated_inference() -> Result<()> {
    use rig_agent::run::{AgentRun, RunSpec};
    use rig_core::{
        completion::ToolDefinition,
        message::{AssistantContent, ToolCall, ToolFunction, ToolName},
        tool::{ToolOutput, ToolResult},
    };
    use std::ops::ControlFlow::{Break, Continue};

    let name = ToolName::new("print")?;
    let tools = [Arc::new(ToolDefinition::new(
        name.clone(),
        "Print a page",
        json!({"type":"object"}),
    ))];
    let calls = ["cover", "index"].map(|page| {
        AssistantContent::ToolCall(ToolCall::from_wire(
            page,
            ToolFunction::new(name.clone(), json!({"page": page})),
        ))
    });
    let first = MockTurn::from_contents(calls).with_usage(Usage::new().total_tokens(7));
    let raw = first.raw()?;
    let model = Model::from_turns([first]);
    let spec = RunSpec {
        max_turns: Some(2),
        ..RunSpec::new()
    };
    let mut run = AgentRun::from_spec(&spec, "print", None);
    drop(model.drive(&mut run, &spec, &tools));
    ensure!(run.turn() == 0 && model.request_count() == 0);
    let Continue(calls) = model.drive(&mut run, &spec, &tools).await? else {
        anyhow::bail!("missing proposals")
    };
    let [a, b] = calls.as_slice() else {
        anyhow::bail!("expected a pair")
    };
    let answer = |output| ToolResult::success(ToolOutput::text(output));
    run.answer(b.clone().answer(answer("second")))?;
    let mut restored: AgentRun = serde_json::from_slice(&serde_json::to_vec(&run)?)?;
    ensure!(
        restored
            .answer(b.clone().answer(answer("duplicate")))
            .is_err()
    );
    let next = Model::from_turns([MockTurn::text("done").with_usage(Usage::new().total_tokens(3))])
        .erase();
    let pending = next.drive(&mut restored, &spec, &tools).await?;
    ensure!(
        matches!(pending, Continue(ref open) if matches!(open.as_slice(), [call] if call.id() == a.id()))
    );
    ensure!(restored.turn() == 1 && restored.messages().len() == 2);
    restored.answer(a.clone().answer(answer("first")))?;
    let Break(reply) = next.drive(&mut restored, &spec, &tools).await? else {
        anyhow::bail!("pending after both answers")
    };
    ensure!(reply.output() == "done" && reply.usage.total_tokens == Some(10));
    ensure!(reply.completion_calls.first().context("first call")?.raw == raw);
    let results: Vec<_> = reply
        .messages
        .iter()
        .flat_map(Message::results)
        .map(|result| result.call.to_string())
        .collect();
    ensure!(results == ["cover", "index"]);
    ensure!(model.request_count() == 1 && restored.turn() == 2);
    ensure!(matches!(
        model.drive(&mut restored, &spec, &[]).await?,
        Break(_)
    ));
    ensure!(model.request_count() == 1);
    Ok(())
}

#[tokio::test]
async fn incomplete_unary_proposal_is_not_executable() -> Result<()> {
    use rig_agent::run::{AgentRun, RunSpec};
    use rig_core::{
        completion::ToolDefinition,
        message::ToolName,
        providers::openai::OpenAIConfig,
        test_utils::RecordingHttpClient,
        tool::{ToolOutput, ToolResult},
    };
    use std::ops::ControlFlow::Continue;

    // Both argument objects parse. Only the provider knows which call finished.
    let body = json!({
        "id": "resp_1", "object": "response", "model": "gpt-5.4",
        "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {"input_tokens": 5, "output_tokens": 8, "total_tokens": 13},
        "output": [
            {"type": "function_call", "id": "fc_1", "call_id": "ready",
             "name": "print", "arguments": "{}", "status": "completed"},
            {"type": "function_call", "id": "fc_2", "call_id": "cut",
             "name": "print", "arguments": "{}", "status": "incomplete"}
        ]
    });
    let http = RecordingHttpClient::new(body.to_string());
    let model = OpenAIConfig::new("sk-test")
        .connect(http.clone())
        .responses("gpt-5.4");
    let tools = [Arc::new(ToolDefinition::new(
        ToolName::new("print")?,
        "Print a page",
        json!({"type": "object"}),
    ))];
    let spec = RunSpec::new();
    let mut run = AgentRun::from_spec(&spec, "print", None);
    let Continue(calls) = model.drive(&mut run, &spec, &tools).await? else {
        anyhow::bail!("missing completed proposal")
    };
    ensure!(http.requests().len() == 1 && run.usage().total_tokens == Some(13));
    let [receipt] = run.completion_calls() else {
        anyhow::bail!("expected one billed turn")
    };
    ensure!(receipt.finish_reason == Some(FinishReason::Length));
    let ids: Vec<_> = calls.iter().map(|call| call.id().to_string()).collect();
    ensure!(ids == ["ready"], "executable proposals: {ids:?}");
    let ready = calls.into_iter().next().context("completed call")?;
    run.answer(ready.answer(ToolResult::success(ToolOutput::text("printed"))))?;
    let results = run.messages().last().context("paired results")?;
    let mut results = results.results();
    let first = results.next().context("completed result")?;
    let second = results.next().context("cut-off feedback")?;
    ensure!(first.call.to_string() == "ready" && !first.is_error);
    ensure!(second.call.to_string() == "cut" && second.is_error);
    ensure!(results.next().is_none());
    Ok(())
}

#[tokio::test]
async fn interrupted_drive_reissues_the_same_turn_to_the_next_model() -> Result<()> {
    use futures::FutureExt;
    use rig_agent::run::{AgentRun, RunSpec};
    use std::ops::ControlFlow::Break;

    let spec = RunSpec::new();
    let mut run = AgentRun::new("resume").max_turns(1);
    run.set_previous_model("old".into());
    let stalled = Model::new(MockScript::new("vendor").with_id("stalled"), HoldsTail);
    ensure!(stalled.drive(&mut run, &spec, &[]).now_or_never().is_none());
    let mut run: AgentRun = serde_json::from_slice(&serde_json::to_vec(&run)?)?;
    ensure!(run.turn() == 1 && run.completion_calls().is_empty());
    ensure!(run.previous_model().map(|id| id.as_str()) == Some("stalled"));
    let model =
        Model::from_turns([MockTurn::text("done").with_usage(Usage::new().total_tokens(11))])
            .erase();
    let Break(reply) = model.drive(&mut run, &spec, &[]).await? else {
        anyhow::bail!("unexpected tool")
    };
    ensure!(
        run.previous_model().map(|id| id.as_str())
            == Some(model.id().unwrap_or_else(|| model.name()))
    );
    ensure!(run.turn() == 1 && run.completion_calls().len() == 1);
    ensure!(reply.output() == "done" && reply.usage.total_tokens == Some(11));
    Ok(())
}
