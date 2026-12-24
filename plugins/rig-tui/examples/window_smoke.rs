//! Run the shared editor without a model or a terminal. The Wayland smoke
//! job types `hello` into the window and waits for the editor to receive it.

use rig_harness::prelude::*;
use rig_tui::{Editor, MainEditor, TuiPlugin, WindowPlugin};

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins((HeadlessPlugins, RigHarnessPlugins, TuiPlugin, WindowPlugin))
        .add_systems(Update, received);
    rig_harness::run(app)
}

fn received(
    editors: Query<&Editor, (With<MainEditor>, Changed<Editor>)>,
    mut exits: MessageWriter<AppExit>,
) {
    for editor in &editors {
        eprintln!("Window editor: {} bytes", editor.text().len());
        if editor.text() == "hello" {
            println!("Window editor received hello");
            exits.write(AppExit::Success);
        }
    }
}
