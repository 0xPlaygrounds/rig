"""Have the window example tell when it learns that its window is closed."""
from pathlib import Path
p=Path('plugins/rig-computer-use/examples/life.rs'); s=p.read_text(); a='    rig_harness::run(app)\n'; assert s.count(a)==1
p.write_text(s.replace(a,'''    app.add_observer(|seen: On<rig_tui::WindowPresence>| {
        if matches!(seen.event(), rig_tui::WindowPresence::Closed)
            && let Some(root) = std::env::var_os("RIG_LIFE")
        {
            let _ = fs::write(PathBuf::from(root).join("presence"), "closed");
        }
    });
'''+a))
