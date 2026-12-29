//! What the shown agent is doing, in the terminal view's status line, from
//! the harness's [`Activity`]. While it works, its status says what it does
//! and, once it has lasted a few seconds, for how long. The bars before it
//! are the [`animation`]'s. The calls it left running in the background get
//! a row each above the input.

use rig_harness::prelude::*;

pub mod animation;
#[cfg(feature = "tui")]
mod background;

/// Shows each agent's [`Activity`] in its status line, and the shown agent's
/// background calls above the input; nothing without the `tui` feature.
#[derive(Default)]
pub struct ActivityPlugin;

impl Plugin for ActivityPlugin {
    fn build(&self, app: &mut App) {
        app.ensure_plugin(rig_harness::activity::ActivityPlugin);
        #[cfg(feature = "tui")]
        {
            app.register_required_components::<Agent, StatusClock>()
                .init_resource::<rig_ecs::retry::RetryPolicy>()
                .init_resource::<Time<Real>>()
                .configure_sets(
                    PostUpdate,
                    ActivitySystems.before(rig_tui::StatusSystems::Show),
                )
                .add_systems(PostUpdate, show_status.in_set(rig_tui::StatusSystems::Show));
            rig_tui::AppStatusPartsExt::add_status_part(app, &STATUS, "What it is doing");
        }
    }

    // In `finish`, after every plugin's `build`, so the order they were
    // added in does not matter.
    #[cfg(feature = "tui")]
    fn finish(&self, app: &mut App) {
        if app.is_plugin_added::<rig_tui::TuiViewPlugin>() && app.runs_front(rig_tui::FRONT) {
            background::show(app);
        }
    }
}

/// Where an agent's status is in the status line.
#[cfg(feature = "tui")]
const STATUS: rig_tui::StatusItem =
    rig_tui::StatusItem::new("status", rig_tui::Side::Left, 50, u8::MAX);

/// When an agent's status last changed, on Bevy's real clock, and the
/// whole seconds its status line shows since then, if any.
#[cfg(feature = "tui")]
#[derive(Component, Default)]
struct StatusClock {
    status: ActivityStatus,
    since: Duration,
    shown: Option<u64>,
    step: Option<usize>,
}

/// The seconds a status lasts before its clock shows, so short steps do
/// not flicker.
#[cfg(feature = "tui")]
const CLOCK_AFTER: u64 = 5;

/// Each agent's status, in its status line: green when idle, yellow at
/// work, after the [`animation`]'s bars when it runs, red waiting to retry. Work that has lasted
/// [`CLOCK_AFTER`] seconds shows how long, such as `thinking… 1m12s`, so a
/// silent model does not look frozen.
#[cfg(feature = "tui")]
fn show_status(
    mut agents: Query<(Ref<Activity>, &mut StatusClock, &mut rig_tui::StatusItems)>,
    time: Res<Time<Real>>,
    policy: Res<rig_ecs::retry::RetryPolicy>,
    pulse: Option<Res<animation::Pulse>>,
) {
    use rig_tui::Tone;
    let now = time.elapsed();
    for (activity, mut clock, mut items) in &mut agents {
        if clock.status != activity.status {
            clock.status = activity.status.clone();
            clock.since = now;
        }
        let seconds = now.saturating_sub(clock.since).as_secs();
        let busy = activity.status.works();
        let shown = (busy && seconds >= CLOCK_AFTER).then_some(seconds);
        let step = pulse
            .as_ref()
            .and_then(|pulse| pulse.step())
            .filter(|_| busy);
        if !activity.is_changed() && shown == clock.shown && step == clock.step {
            continue;
        }
        clock.shown = shown;
        clock.step = step;
        // No bars without the animation; still ones while it stands.
        let wave = pulse
            .as_ref()
            .map(|_| format!("{} ", animation::wave(step)));
        let wave = wave.unwrap_or_default();
        let elapsed = shown.map_or_else(String::new, |s| format!(" {}", lasted(s)));
        let shown = match &activity.status {
            ActivityStatus::Idle => STATUS.says("idle", Tone::Green),
            ActivityStatus::Asking(title) => STATUS.says(format!("asking: {title}"), Tone::Cyan),
            ActivityStatus::Retrying { attempt, seconds } => STATUS.says(
                format!("retry {attempt}/{} in {seconds}s…", policy.max_retries),
                Tone::Red,
            ),
            status => STATUS.says(format!("{wave}{status}…{elapsed}"), Tone::Yellow),
        };
        items.show(shown);
    }
}

/// `seconds` as `12s`, `4m03s` or `1h02m`.
#[cfg(feature = "tui")]
fn lasted(seconds: u64) -> String {
    let (hours, minutes) = (seconds / 3600, seconds / 60 % 60);
    if hours > 0 {
        format!("{hours}h{minutes:02}m")
    } else if minutes > 0 {
        format!("{minutes}m{:02}s", seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

#[cfg(test)]
mod tests;
