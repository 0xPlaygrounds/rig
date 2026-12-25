//! Run the shared editor without a model or a terminal. The Wayland smoke
//! job types `hello` into the window and waits for the editor to receive it.
//!
//! With `COMMAND_SEARCH_LOG` set to a file, it also has two slash commands and
//! writes what the editor, its completion and the commands did there, for
//! `command_search_smoke.sh`, in a window or a terminal.

use std::fs::File;
use std::io::Write;

use rig_harness::prelude::*;
use rig_tui::{Editor, InputContext, MainEditor, Sent, TuiPlugin, WindowPlugin};

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins((HeadlessPlugins, RigHarnessPlugins, TuiPlugin, WindowPlugin))
        .add_systems(Update, received);
    if let Some(path) = std::env::var_os("COMMAND_SEARCH_LOG") {
        match File::create(path) {
            Ok(file) => search_commands(&mut app, file),
            Err(failure) => {
                eprintln!("could not create the event log: {failure}");
                return AppExit::from_code(1);
            }
        }
    }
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

/// Where the events go, a line each: the terminal view takes stdout.
#[derive(Resource)]
struct Events(File);

impl Events {
    fn note(&mut self, event: &str) {
        if let Err(failure) = writeln!(self.0, "{event}") {
            eprintln!("could not write the event log: {failure}");
        }
    }
}

fn search_commands(app: &mut App, file: File) {
    app.insert_resource(Events(file))
        .add_command(
            "lantern",
            "Inspect the lighthouse log",
            |_: In<NoArgs>, mut events: ResMut<Events>| events.note("ran:lantern"),
        )
        .add_command(
            "compact",
            "Summarize older messages to free context",
            |_: In<NoArgs>, mut events: ResMut<Events>| events.note("ran:compact"),
        )
        .add_systems(Last, note_events);
}

fn note_events(
    editors: Query<&Editor, (With<MainEditor>, Changed<Editor>)>,
    context: Res<InputContext>,
    mut sent: MessageReader<Sent>,
    mut recalled: MessageReader<Recalled>,
    mut events: ResMut<Events>,
    mut listed: Local<Option<String>>,
) {
    for Sent(text) in sent.read() {
        events.note(&format!("sent:{text}"));
    }
    for message in recalled.read() {
        let why = message.why.as_deref().unwrap_or_default();
        events.note(&format!("recalled:{}:{why}", message.text));
    }
    for editor in &editors {
        events.note(&format!("editor:{}", editor.text()));
    }
    let menu = context.completion().map(|open| {
        let items: Vec<_> = open.items.iter().map(|item| item.text.as_str()).collect();
        format!("menu:{}=>{}", open.query, items.join(","))
    });
    if *listed != menu {
        events.note(menu.as_deref().unwrap_or("menu closed"));
        *listed = menu;
    }
}
