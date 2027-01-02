//! Desktop notifications come from the window's node, not an editable frame.
use super::*;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Notifications {
    working: BTreeSet<String>,
    asked: BTreeMap<String, u64>,
}

impl Notifications {
    pub(super) fn tell(&mut self, tab: &Tab, inner: &Inner, tells: &[Tell]) {
        let Some(Tell::World { agents, .. }) = tells
            .iter()
            .rev()
            .find(|tell| matches!(tell, Tell::World { .. }))
        else {
            return;
        };
        let live = |key: &String| agents.iter().any(|agent| agent.target == *key);
        self.working.retain(live);
        self.asked.retain(|key, _| live(key));
        for agent in agents.iter().filter(|agent| !agent.old) {
            let key = &agent.target;
            let waiting = agent.state == "Waiting";
            if !waiting {
                self.asked.remove(key);
            }
            if agent.state == "Working" {
                self.working.insert(key.clone());
                continue;
            }
            let ended = !waiting && self.working.remove(key);
            if inner.news.is_none() || inner.page.visible(key).is_some() {
                continue;
            }
            let Some((target, incarnation)) = inner.page.listing(key) else {
                continue;
            };
            let text = if waiting {
                let since = agent.about.as_ref().map_or(0, |about| about.since);
                if self.asked.insert(key.clone(), since) == Some(since) {
                    continue;
                }
                "asks you"
            } else if ended && agent.unseen {
                "finished"
            } else {
                continue;
            };
            let message = format!("{} / {} {text}.", agent.node, agent.name);
            let tab = tab.clone();
            let key = key.clone();
            let router = inner.choice.clone();
            tokio::spawn(async move {
                let op = Op::Settings {
                    incarnation: incarnation.clone(),
                    revision: None,
                };
                let Ok(Reply::Settings(data)) = router.ask(rig_nodes::Request { target, op }).await
                else {
                    return;
                };
                let enabled = data
                    .get("sections")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .flat_map(|section| section["fields"].as_array().into_iter().flatten())
                    .find(|field| field["path"] == json!(["multiplexer", "notify"]))
                    .is_none_or(|field| field["value"] != false);
                if !enabled {
                    return;
                }
                let inner = tab.lock();
                if inner.news.is_none()
                    || inner.page.visible(&key).is_some()
                    || inner
                        .page
                        .listing(&key)
                        .is_none_or(|(_, run)| run != incarnation)
                {
                    return;
                }
                tokio::task::spawn_blocking(move || deliver(&message));
            });
        }
    }
}

fn notification(message: &str) -> std::process::Command {
    #[cfg(target_os = "macos")]
    let args = [
        "/usr/bin/osascript",
        "-e",
        "on run argv",
        "-e",
        "display notification (item 1 of argv) with title \"Rig\"",
        "-e",
        "end run",
        "--",
        message,
    ];
    // Freedesktop notification bodies can contain markup. AppleScript takes plain text.
    #[cfg(not(target_os = "macos"))]
    let body = message
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    #[cfg(not(target_os = "macos"))]
    let args = ["notify-send", "--", "Rig", body.as_str()];
    let [program, args @ ..] = args;
    #[allow(
        clippy::disallowed_methods,
        reason = "desktop notifications run outside the tool session"
    )]
    let mut command = std::process::Command::new(program);
    rig_harness_protocol::without_secrets(&mut command)
        .args(args)
        .stdin(std::process::Stdio::null());
    command
}

fn deliver(message: &str) {
    let _ = notification(message).status();
}

#[cfg(test)]
mod tests;
