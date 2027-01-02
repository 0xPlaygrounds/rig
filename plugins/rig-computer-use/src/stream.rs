//! A node can ask for the latest picture of an agent's virtual desktop, never the user's screen.

use crate::desk::Place;
use crate::screen::{Picture, Screen, lock, png, shrink};
use crate::tool::AgentDesktop;
use base64::{Engine, engine::general_purpose::STANDARD};
use rig_harness::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::time::timeout;

pub fn add(app: &mut App) {
    let Ok(run) = std::env::var("RIG_NODE_RUN") else {
        return;
    };
    let path = RigHome::of(app.world()).desktop_socket(std::process::id());
    let screens = Arc::new(Mutex::new(HashMap::new()));
    let shared = screens.clone();
    app.add_systems(
        PostUpdate,
        move |agents: Query<(&AgentId, &AgentDesktop)>| {
            let mut views = lock(&screens);
            views.clear();
            for (id, held) in &agents {
                if let Some(place) = held.0.place() {
                    views.insert(id.0.clone(), Arc::downgrade(&place.desk().screen));
                }
            }
        },
    );
    app.add_systems(PostStartup, move |rt: Res<TokioRuntime>| {
        let (path, run, screens) = (path.clone(), run.clone(), shared.clone());
        rt.0.spawn(async move {
            // A process killed without cleanup can leave its socket at this PID.
            if std::fs::symlink_metadata(&path).is_ok_and(|m| {
                use std::os::unix::fs::FileTypeExt;
                m.file_type().is_socket()
            }) {
                std::fs::remove_file(&path).ok();
            }
            let Ok(listener) = UnixListener::bind(&path) else {
                return;
            };
            let mut jobs = tokio::task::JoinSet::new();
            while let Ok((wire, _)) = listener.accept().await {
                while jobs.try_join_next().is_some() {}
                if jobs.len() >= 4 {
                    continue;
                }
                let (run, screens) = (run.clone(), screens.clone());
                jobs.spawn(async move {
                    timeout(Duration::from_secs(3), answer(wire, &screens, &run))
                        .await
                        .ok();
                });
            }
        });
    });
}

async fn answer(
    mut wire: UnixStream,
    screens: &Mutex<HashMap<String, Weak<Screen>>>,
    run: &str,
) -> Option<()> {
    let mut bytes = Vec::new();
    (&mut wire).take(4097).read_to_end(&mut bytes).await.ok()?;
    let (asked, agent, after): (String, String, u64) = serde_json::from_slice(&bytes).ok()?;
    if asked != run || bytes.len() > 4096 {
        return None;
    }
    let weak = lock(screens).get(&agent)?.clone();
    let screen = weak.upgrade()?;
    let (frame, png) = tokio::task::spawn_blocking(move || {
        let picture = screen.after(after)?;
        let data = if picture.frame == after {
            String::new()
        } else {
            encode(&picture)?
        };
        Some((picture.frame, data))
    })
    .await
    .ok()??;
    if !lock(screens)
        .get(&agent)
        .is_some_and(|now| now.ptr_eq(&weak))
        || weak.strong_count() == 0
    {
        return None;
    }
    wire.write_all(&frame.to_le_bytes()).await.ok()?;
    wire.write_all(png.as_bytes()).await.ok()
}

// Leave room for base64 and the envelope in a 512 KiB reply. Only downsize
// pictures too large to fit, never divide one across conversation requests.
fn encode(picture: &Picture) -> Option<String> {
    let mut size = picture.size;
    let mut pixels = picture.pixels.clone();
    loop {
        let bytes = png(&pixels, size).ok()?;
        if bytes.len() <= 375 * 1024 {
            return Some(STANDARD.encode(bytes));
        }
        let smaller = size.map(|side| (side / 2).max(1));
        if smaller == size {
            return None;
        }
        pixels = Arc::new(shrink(&pixels, size, smaller));
        size = smaller;
    }
}

#[cfg(test)]
mod tests;
