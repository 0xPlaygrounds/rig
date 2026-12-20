use super::*;
use tokio::sync::mpsc::channel;

#[tokio::test]
async fn closing_the_target_finishes_only_outstanding_reports() {
    for (deliver, settle) in [(false, false), (true, false), (true, true)] {
        let mut app = App::new();
        install(&mut app);
        app.update();
        let world = app.world_mut();
        let agent = spawn_root(world, Name::new("worker")).id();
        let (stream, mut replies) = channel(2);
        let line = json!({"id":1,"send":{"to":1,"from":"peer","text":"go"}});
        let request = Request::call(line, &stream).await;
        assert!(request.is_ok());
        if let Ok(request) = request {
            world.trigger(request);
        }
        world.flush();
        let receipt = replies.try_recv().ok().unwrap_or_default();
        assert_eq!(receipt.get("sent"), Some(&json!(true)));
        if deliver {
            let message = world
                .query_filtered::<Entity, With<Incoming>>()
                .single(world)
                .unwrap_or(Entity::PLACEHOLDER);
            let turn = world.spawn((TurnOf(agent), ForAgent(agent))).id();
            world.entity_mut(message).insert(DeliveredIn(turn));
            world.despawn(message);
            assert!(replies.try_recv().is_err());
            if settle {
                world.entity_mut(turn).insert((
                    TurnOutcome::Answered(message::Message::assistant("done")),
                    Settled,
                ));
            }
        }
        world.despawn(agent);
        world.flush();
        let reply = replies.try_recv().ok().unwrap_or_default();
        assert_eq!(reply.pointer("/report/request"), receipt.get("request"));
        let text = if settle {
            "done"
        } else {
            "Turn failed: target disappeared"
        };
        assert_eq!(reply.pointer("/report/text"), Some(&json!(text)));
        assert!(replies.try_recv().is_err());
        assert!(world.resource::<Reports>().0.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn full_stream_rejects_before_delivery_and_cleanup_keeps_other_routes() {
    let result: std::io::Result<()> = async {
        let mut app = App::new();
        install(&mut app);
        app.update();
        let world = app.world_mut();
        let agent = spawn_root(world, Name::new("worker")).id();
        let (first, mut first_rx) = channel(2);
        let (other, mut other_rx) = channel(2);
        let send = |id: u64| json!({"id":id,"send":{"to":1,"from":"peer","text":"go"}});
        world.trigger(Request::call(send(1), &first).await?);
        let accepted = first_rx.try_recv().map_err(std::io::Error::other)?;
        assert_eq!(accepted.get("sent"), Some(&json!(true)));
        // The first report is still pending. A second send cannot get a report
        // slot, but its rejection and a subsequent list must still be writable.
        let second = Request::call(send(2), &first);
        world.trigger(tokio::time::timeout(Duration::from_secs(1), second).await??);
        let busy = first_rx.try_recv().map_err(std::io::Error::other)?;
        assert_eq!(busy.get("id"), Some(&json!(2)));
        assert!(busy.get("error").is_some());
        world.trigger(Request::call(json!({"id":3,"list":{}}), &first).await?);
        assert!(first_rx.try_recv().is_ok_and(|v| v.get("agents").is_some()));
        world.trigger(Request::call(send(4), &other).await?);
        let live = other_rx.try_recv().map_err(std::io::Error::other)?;
        world.flush();
        assert_eq!(world.query::<&Incoming>().iter(world).count(), 2);
        world.trigger(Request::Closed(first.clone()));
        assert_eq!(first.capacity(), 2);
        world.despawn(agent);
        world.flush();
        let report = other_rx.try_recv().map_err(std::io::Error::other)?;
        assert_eq!(report.pointer("/report/request"), live.get("request"));
        assert!(first_rx.try_recv().is_err() && other_rx.try_recv().is_err());
        Ok(())
    }
    .await;
    assert!(result.is_ok(), "{result:?}");
}
