use super::*;
use crate::reload::tests::{app_in_a_turn, slash_commands};
use crate::reload::{Channel, Rebuild, ReloadStatus};

/// With the reload plugin left out, `/update` runs and `/reload` is no
/// command, so `/reload cancel` leaves a queued update alone.
#[test]
fn without_the_reload_plugin_update_runs_and_reload_is_no_command() {
    let (mut app, agent) = app_in_a_turn(UpdatePlugin);
    let commands = slash_commands(app.world_mut());
    assert!(
        commands.iter().any(|name| name == "/update"),
        "{commands:?}"
    );
    assert!(
        !commands.iter().any(|name| name == "/reload"),
        "{commands:?}"
    );

    let queued = ReloadStatus::Queued {
        agent,
        rebuild: Rebuild::Update(Channel::Installed),
    };
    app.world_mut().insert_resource(queued.clone());
    app.world_mut()
        .trigger(RunCommand::new(agent, "reload cancel"));
    app.update();
    assert_eq!(*app.world().resource::<ReloadStatus>(), queued);

    app.world_mut()
        .trigger(RunCommand::new(agent, "update cancel"));
    app.update();
    assert_eq!(*app.world().resource::<ReloadStatus>(), ReloadStatus::Idle);
}

#[test]
fn the_words_after_update_name_the_channel_and_a_wrong_one_is_refused() {
    let words = |text: &str| {
        let args = CommandArgs {
            agent: Entity::PLACEHOLDER,
            args: text.to_owned(),
            mode: DeliveryMode::Steer,
        };
        let (args, rebuild) = named(In(args));
        (args.args, rebuild.command())
    };
    assert_eq!(words(""), (String::new(), "update"));
    assert_eq!(words("main"), (String::new(), "update main"));
    assert_eq!(words("rc now"), ("now".to_owned(), "update rc"));
    assert_eq!(words("now"), ("now".to_owned(), "update"));

    let (mut app, agent) = app_in_a_turn(UpdatePlugin);
    app.world_mut()
        .trigger(RunCommand::new(agent, "update mian"));
    app.update();
    assert_eq!(*app.world().resource::<ReloadStatus>(), ReloadStatus::Idle);
}
