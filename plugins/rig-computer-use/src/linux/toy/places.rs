//! Where she lives: on each screen where the person last put her, or else at its right, a little above
//! the bottom.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use bevy::math::{DVec2, IVec2};
use bevy::prelude::Resource;
use serde::{Deserialize, Serialize};

use crate::figure::GROUND;
use crate::fox::{MARGIN, SCALE, SIDE};

/// How far up her feet are by default, as a part of the screen's height: on the upper edge of the
/// field that Rig's page has for a message, when its window is as large as the screen.
const UP: f64 = 0.115;

/// The file in which an app keeps where she was put. Without one she forgets it as the app ends.
#[derive(Resource, Clone, Debug)]
pub struct KeptIn(pub PathBuf);

#[derive(Debug, Default)]
pub struct Places {
    file: Option<PathBuf>,
    kept: Kept,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Kept {
    /// The screen where she was put last.
    #[serde(default)]
    last: Option<String>,
    /// Her middle on each, as a part of its width and height, so that it holds for another scale.
    #[serde(default)]
    at: BTreeMap<String, [f64; 2]>,
}

impl Places {
    /// Those of `file`. One that cannot be read is as none.
    pub fn open(file: Option<&Path>) -> Self {
        let read = file.and_then(|file| fs::read(file).ok());
        let kept = read.and_then(|bytes| serde_json::from_slice(&bytes).ok());
        Self {
            file: file.map(Path::to_path_buf),
            kept: kept.unwrap_or_default(),
        }
    }

    pub fn last(&self) -> Option<&str> {
        self.kept.last.as_deref()
    }

    /// Where her middle goes on the screen of this name and size, in logical pixels.
    pub fn on(&self, name: Option<&str>, size: IVec2) -> DVec2 {
        let size = size.as_dvec2();
        let kept = name.and_then(|name| self.kept.at.get(name));
        let kept = kept.filter(|at| at.iter().all(|part| (0.0..=1.0).contains(part)));
        kept.map_or_else(
            || {
                let right = (MARGIN + SIDE / SCALE / 2) as f64;
                DVec2::new(size.x - right, size.y * (1.0 - UP) - GROUND)
            },
            |at| DVec2::from(*at) * size,
        )
    }

    /// The person put her middle there on the screen of this name and size.
    pub fn keep(&mut self, name: &str, size: IVec2, at: DVec2) {
        let part = (at / size.as_dvec2().max(DVec2::ONE)).clamp(DVec2::ZERO, DVec2::ONE);
        self.kept.at.insert(name.to_owned(), part.to_array());
        self.kept.last = Some(name.to_owned());
        let Some(file) = &self.file else {
            return;
        };
        // Whole at once. If it fails she is only back at her usual place the next time.
        let new = file.with_extension("new");
        let written = serde_json::to_vec(&self.kept).map_err(Into::into);
        let written = written.and_then(|bytes| fs::write(&new, bytes));
        written.and_then(|()| fs::rename(&new, file)).ok();
    }
}

#[cfg(test)]
mod tests;
