use super::*;
use tokio::sync::mpsc::unbounded_channel;

#[test]
fn closing_the_target_finishes_only_outstanding_reports() {
    for (deliver, settle) in [(false, false), (true, false), (true, true)] {
        let mut app = App::new();
        install(&mut app);
        app.update();
        let world = app.world_mut();
        let agent = spawn_root(world, Name::new("worker")).id();
        let (stream, mut replies) = unbounded_channel();
        world.trigger(Request(
            json!({"id":1,"send":{"to":1,"from":"peer","text":"go"}}),
            stream,
        ));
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
