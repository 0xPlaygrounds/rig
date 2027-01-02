//! Files awaiting submission live only on the owning session. The peer's name
//! is a label, never a path. A completed upload gets a new, immutable handle.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use rig_harness::rig_core::conversation::{FILE_CLOSE, FILE_OPEN};
use rig_harness::rig_core::message::{DocumentSourceKind, ImageMediaType, Message, UserContent};
use serde_json::json;
use std::time::{Duration, Instant};

const MAX: usize = 8 * 1024 * 1024;
const CHUNK: usize = 40 * 1024;

#[derive(Resource, Default)]
pub(crate) struct Files(Vec<File>);

struct File {
    peer: String,
    agent: Entity,
    id: String,
    name: String,
    kind: String,
    data: Vec<u8>,
    ready: Option<String>,
    begun: Instant,
}

impl Files {
    pub(crate) fn expire(mut files: ResMut<Self>) {
        files
            .0
            .retain(|file| file.begun.elapsed() < Duration::from_secs(3600));
    }

    pub(crate) fn put(
        &mut self,
        peer: &str,
        agent: Entity,
        command: &rig_nodes::SessionCommand,
    ) -> Result<Reply, Reject> {
        let rig_nodes::SessionCommand::Put {
            id,
            name,
            kind,
            at,
            more,
            data,
        } = command
        else {
            return Err(Reject::Invalid);
        };
        if !(1..=128).contains(&id.len())
            || !(1..=255).contains(&name.len())
            || name.contains(['/', '\\', '"'])
            || name.chars().any(char::is_control)
            || kind.len() > 128
            || data.len() > CHUNK
        {
            return Err(Reject::Invalid);
        }
        let bytes = STANDARD.decode(data).map_err(|_| Reject::Invalid)?;
        let end = at
            .checked_add(bytes.len())
            .filter(|end| *end <= MAX)
            .ok_or(Reject::Invalid)?;
        if bytes.is_empty() && (*more || *at != 0) {
            return Err(Reject::Invalid);
        }
        let total: usize = self.0.iter().map(|f| f.data.len()).sum();
        let file = self
            .0
            .iter()
            .position(|f| f.peer == peer && f.agent == agent && f.id == *id);
        let index = if let Some(index) = file {
            index
        } else {
            if *at != 0 || self.0.len() >= 64 {
                return Err(Reject::Invalid);
            }
            self.0.push(File {
                peer: peer.into(),
                agent,
                id: id.clone(),
                name: name.clone(),
                kind: kind.clone(),
                data: Vec::new(),
                ready: None,
                begun: Instant::now(),
            });
            self.0.len() - 1
        };
        let file = self.0.get_mut(index).ok_or(Reject::Missing)?;
        if file.name != *name || file.kind != *kind {
            return Err(Reject::Conflict);
        }
        if *at == file.data.len() && file.ready.is_none() {
            if total + bytes.len() > 8 * MAX {
                return Err(Reject::Busy);
            }
            file.data.extend(bytes);
            if !more {
                if ImageMediaType::sniff(&file.data).is_none()
                    && (kind.starts_with("image/")
                        || file.data.contains(&0)
                        || std::str::from_utf8(&file.data).is_err())
                {
                    self.0.remove(index);
                    return Ok(Reply::Command(
                        json!({"error":{"why":"invalid","text":"Choose UTF-8 text, PNG, JPEG, GIF or WebP."}}),
                    ));
                }
                file.ready = Some(uuid::Uuid::new_v4().to_string());
            }
        } else if file.data.get(*at..end) != Some(bytes.as_slice())
            || *more != (end < file.data.len() || file.ready.is_none())
        {
            return Err(Reject::Conflict);
        }
        Ok(Reply::Command(json!({"ok":{"id":file.ready,"at":end}})))
    }

    pub(crate) fn take(
        &mut self,
        peer: &str,
        agent: Entity,
        ids: &[String],
    ) -> Result<Vec<MessagePart>, Reject> {
        if ids.len() > 8 || ids.iter().collect::<std::collections::HashSet<_>>().len() != ids.len()
        {
            return Err(Reject::Invalid);
        }
        let mut parts = Vec::new();
        for id in ids {
            let file = self
                .0
                .iter()
                .find(|f| f.peer == peer && f.agent == agent && f.ready.as_ref() == Some(id))
                .ok_or(Reject::Missing)?;
            let content = if let Some(kind) = ImageMediaType::sniff(&file.data) {
                UserContent::image_base64(STANDARD.encode(&file.data), Some(kind), None)
            } else {
                let text = std::str::from_utf8(&file.data).map_err(|_| Reject::Invalid)?;
                UserContent::text(format!("{FILE_OPEN}{}\">\n{text}{FILE_CLOSE}", file.name))
            };
            parts.push(MessagePart::Attachment(Attachment {
                label: file.name.clone(),
                content,
            }));
        }
        self.0
            .retain(|f| !f.ready.as_ref().is_some_and(|id| ids.contains(id)));
        Ok(parts)
    }
}

/// Only user images saved in the conversation are readable, never a URL or a local file.
pub(crate) fn image(world: &World, agent: Entity, row: &str, at: usize) -> Option<Reply> {
    let (id, index) = row.rsplit_once('.')?;
    let log = world.get::<Conversation>(agent)?;
    let entry = log.entries().find(|e| e.id.to_string() == id)?;
    let Message::User { content } = entry.message else {
        return None;
    };
    let UserContent::Image(image) = content.get(index.parse::<usize>().ok()?)? else {
        return None;
    };
    let DocumentSourceKind::Base64(data) = &image.data else {
        return None;
    };
    let kind = match image.media_type.as_ref()? {
        ImageMediaType::PNG => "image/png",
        ImageMediaType::JPEG => "image/jpeg",
        ImageMediaType::GIF => "image/gif",
        ImageMediaType::WEBP => "image/webp",
        _ => return None,
    };
    let end = at.saturating_add(CHUNK).min(data.len());
    Some(Reply::Command(
        json!({"ok":{"kind":kind, "data":data.get(at..end)?,"more":end<data.len()}}),
    ))
}

#[cfg(test)]
mod tests;
