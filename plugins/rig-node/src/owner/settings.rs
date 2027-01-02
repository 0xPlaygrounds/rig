//! Describe only the settings registered by this session, not the contents of its file.
use super::*;
use rig_harness::harness_protocol::fs;
use serde_json::json;

pub(super) struct Form {
    path: PathBuf,
    readers: Settings,
    // A public revision must not be a guessable hash of credentials.
    seen: Option<(String, String)>,
}

impl Form {
    pub(super) fn new(path: PathBuf, readers: Settings) -> Self {
        Self {
            path,
            readers,
            seen: None,
        }
    }
    pub(super) fn read(&mut self, known: Option<&str>) -> Reply {
        let Ok(file) = fs::optional(fs::read_to_string(&self.path)) else {
            return Reply::Rejected(Reject::Invalid);
        };
        let text = file.unwrap_or_default();
        let hash = content_hash(text.as_bytes()).0;
        if let Some((before, revision)) = &self.seen
            && *before == hash
            && Some(revision.as_str()) == known
        {
            return Reply::Settings(json!({"revision":revision}));
        }
        let file = Settings::from_toml(&text);
        if !file.problems().is_empty() {
            return Reply::Rejected(Reject::Invalid);
        }
        if self.seen.as_ref().is_none_or(|(before, _)| *before != hash) {
            self.seen = Some((hash, uuid::Uuid::new_v4().to_string()));
        }
        let revision = self.seen.as_ref().map(|(_, rev)| rev);
        let data = json!({"revision":revision,"sections":self.readers.sections(&file)});
        if data.to_string().len() > 500 * 1024 {
            return Reply::Rejected(Reject::Invalid);
        }
        Reply::Settings(data)
    }
}
