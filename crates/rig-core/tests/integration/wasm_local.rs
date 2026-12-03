//! On browser wasm, `Serve`, `ErasedHandler::handle`, `Reply::Stream`, and
//! `DynamicTool::new_with_context` accept `!Send`/`!Sync` state (such as `Rc`)
//! held across awaits and stream polls. Compiles only on wasm32 (`cargo check
//! --locked -p rig-core --target wasm32-unknown-unknown --test integration`).
#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

use std::cell::Cell;
use std::rc::Rc;
use std::task::Poll;

use futures::StreamExt;
use rig_core::{
    effect::{EffectId, EffectKind, FamilyDescriptor, HandlerDescriptor, HandlerKey, family},
    message::ToolName,
    serve::{Dispatch, ErasedHandler, Reply, Serve},
    tool::{DynamicTool, ToolContext, ToolOutput},
};

struct LocalStreamHandler(Rc<Cell<u32>>);

impl Serve for LocalStreamHandler {
    type Family = family::Dynamic;

    fn descriptor(&self) -> HandlerDescriptor {
        HandlerDescriptor {
            key: HandlerKey::from("local"),
            family: FamilyDescriptor::Custom {
                kind: "wasm".into(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(&self, _: EffectKind, _: Dispatch) -> Reply {
        let count = Rc::clone(&self.0);
        std::future::ready(()).await;
        count.set(count.get() + 1);
        let stream_count = Rc::clone(&count);
        let mut done = false;
        Reply::Stream(Box::pin(futures::stream::poll_fn(move |_| {
            stream_count.set(stream_count.get() + 1);
            if std::mem::replace(&mut done, true) {
                Poll::Ready(None)
            } else {
                Poll::Pending
            }
        })))
    }
}

/// Exercises `ErasedHandler::handle`, `Reply::Stream`, and
/// `DynamicTool::new_with_context` with `Rc` held across awaits and polls.
pub async fn exercise_local_handler_stream_and_tool(
    name: ToolName,
) -> Result<u32, rig_core::error::ErrorReport> {
    let shared = Rc::new(Cell::new(0u32));
    let handler = ErasedHandler::new(LocalStreamHandler(Rc::clone(&shared)));
    let reply = handler
        .handle(
            EffectKind::Custom {
                kind: std::sync::Arc::from("wasm"),
                payload: serde_json::Value::Null,
            },
            Dispatch::new(EffectId::from_raw(1), true),
        )
        .await;
    let mut stream = reply.into_stream();
    let _ = futures::poll!(stream.next());

    let captured = Rc::clone(&shared);
    let tool = DynamicTool::new_with_context(
        name,
        "local wasm tool",
        serde_json::json!({}),
        move |ctx: &mut ToolContext, args| {
            let local = Rc::clone(&captured);
            Box::pin(async move {
                std::future::ready(()).await;
                local.set(local.get() + 1);
                let _ = ctx;
                Ok(ToolOutput::json(args))
            })
        },
    );
    let _ = ErasedHandler::new(tool)
        .handle(
            EffectKind::ToolCall {
                name: "local".to_owned(),
                args: "{}".to_owned(),
            },
            Dispatch::new(EffectId::from_raw(2), false),
        )
        .await
        .into_outcome()
        .await?;
    Ok(shared.get())
}
