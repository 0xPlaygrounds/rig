//! The family of foxes of this home: each session has one of its own, which is bred when the session
//! is first seen and kept for good.

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use std::{fs as files, io};

use anyhow::{Context, Result, ensure};
use rig_harness_protocol::fs;
use rig_ink::{Fox, Genome, Line};
use rig_nodes::FoxRow;
use serde_json::{Value, json};

/// How many kits are shown to choose from.
const KITS: usize = 9;

pub(super) struct Foxes {
    file: PathBuf,
    line: Mutex<Line>,
}

impl Foxes {
    /// Those of `file`. One that cannot be read is put aside, for no fox is worth a node that does
    /// not start.
    pub(super) fn open(file: PathBuf) -> Self {
        let line = match files::read(&file) {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|_| {
                let _ = files::rename(&file, file.with_extension("unread"));
                Line::default()
            }),
            Err(_) => Line::default(),
        };
        let line = Mutex::new(line);
        Self { file, line }
    }

    /// Does `work` on the family, and keeps it if that is new.
    fn change<T>(&self, work: impl FnOnce(&mut Line) -> T) -> io::Result<T> {
        let mut line = self.line.lock().unwrap_or_else(PoisonError::into_inner);
        let mut next = line.clone();
        let done = work(&mut next);
        if next != *line {
            fs::replace(&self.file, &serde_json::to_vec(&next)?)?;
            *line = next;
        }
        Ok(done)
    }

    /// The fox of `session`. None if a new one could not be kept: another would come the next time.
    pub(super) fn of(&self, session: &str) -> Option<FoxRow> {
        let Fox { name, genes, .. } = self.change(|line| line.of(session)).ok()?;
        Some(FoxRow { name, genes })
    }

    /// The person likes the fox of `session` this much more.
    pub(super) fn like(&self, session: &str, by: u32) {
        let _ = self.change(|line| line.like(session, by));
    }

    /// Answers what the page and the companion ask of the family: `foxes` is all of it, `breed` is
    /// kits that nobody has yet, `fond` is how much more the person likes one, and `set_fox` gives one
    /// to a session. None if `asked` is none of these.
    pub(super) fn answer(&self, asked: &Value) -> Option<Result<Value>> {
        let session = |of: &Value| {
            let session = of.get("session").and_then(Value::as_str);
            session.context("session").map(str::to_owned)
        };
        Some(if asked.get("foxes").is_some() {
            self.change(|line| json!(line)).map_err(Into::into)
        } else if let Some(breed) = asked.get("breed") {
            (|| {
                let from = breed.get("from").cloned().unwrap_or_else(|| json!([]));
                let from: Vec<String> = serde_json::from_value(from)?;
                let seed = uuid::Uuid::new_v4().to_string();
                Ok(self.change(|line| json!(line.litter(&from, KITS, &seed)))?)
            })()
        } else if let Some(fond) = asked.get("fond") {
            (|| {
                let by = fond.get("by").and_then(Value::as_u64).context("by")?;
                let (session, by) = (session(fond)?, u32::try_from(by.min(100))?);
                ensure!(self.change(|line| line.like(&session, by))?, "no such fox");
                Ok(json!(true))
            })()
        } else if let Some(set) = asked.get("set_fox") {
            (|| {
                let (session, fox) = (session(set)?, serde_json::from_value::<Fox>(set.clone())?);
                let name = fox.name.trim();
                ensure!(
                    (1..=24).contains(&name.chars().count()) && !name.contains(char::is_control),
                    "no such name"
                );
                let genome = Genome::new(name, &fox.genes).context("no such genes")?;
                let fox = Fox {
                    genes: genome.digits(),
                    name: genome.name,
                    ..fox
                };
                self.change(|line| line.give(&session, fox))?;
                Ok(json!(true))
            })()
        } else {
            return None;
        })
    }
}

#[cfg(test)]
mod tests;
