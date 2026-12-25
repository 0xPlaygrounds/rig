//! Run the shared editor without a model or a terminal. The Wayland smoke
//! job types `hello` into the window and waits for the editor to receive it,
//! then answers a question that only the person's own hands may.

use rig_harness::ask::{Answer, Ask, Attestation, MinProvenance};
use rig_harness::prelude::*;
use rig_tui::{Editor, MainEditor, TuiPlugin, WindowPlugin};

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins((HeadlessPlugins, RigHarnessPlugins, TuiPlugin, WindowPlugin))
        .add_systems(Update, (received, answered));
    rig_harness::run(app)
}

fn received(
    editors: Query<&Editor, (With<MainEditor>, Changed<Editor>)>,
    asked: Query<(), With<Ask>>,
    mut commands: Commands,
) {
    for editor in &editors {
        eprintln!("Window editor: {} bytes", editor.text().len());
        if editor.text() == "hello" && asked.is_empty() {
            println!("Window editor received hello");
            let ask = Ask::new("Go?")
                .choice("deny", "Deny")
                .choice("allow", "Allow");
            commands.spawn((ask, MinProvenance::Physical));
        }
    }
}

fn answered(
    asks: Query<(&Outcome, Has<Attestation>), (With<Ask>, Added<Outcome>)>,
    mut exits: MessageWriter<AppExit>,
) {
    for (outcome, attested) in &asks {
        let allowed = Answer::of(outcome).is_some_and(|answer| answer.is("allow"));
        println!("Window question allowed {allowed}, attested {attested}");
        exits.write(AppExit::Success);
    }
}
