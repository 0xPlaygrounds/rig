//! Materialize a new crate per revision. No generated code is compiled during drafting.

use std::io;

use rig_core::tool::content_hash;
use rig_harness::harness_protocol::{Home, SessionId, VERSION, config, fs, workflow};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::workflow::Example;

#[derive(Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Draft {
    /// Stable snake_case name. Reuse it to propose an update.
    pub name: String,
    /// When to use it and the expected JSON input. No private data.
    pub description: String,
    /// Rust function body with `team: Workflow` and `input: Value`. Return `Ok(json!(...))`.
    pub code: String,
    /// Synthetic calls and expected decisions. No project data, user messages or credentials.
    pub examples: Vec<Example>,
}

#[derive(Clone)]
pub(super) struct Package {
    pub name: String,
    pub revision: SessionId,
    pub sources: workflow::Sources,
}

impl Draft {
    pub fn package(&self, home: &Home) -> io::Result<Package> {
        let name = &self.name;
        let revision = SessionId::generate();
        workflow::directory(home, name, &revision)?;
        if self.code.trim().is_empty()
            || self.code.len() > 32 * 1024
            || self.description.trim().is_empty()
            || self.description.len() > 512
            || self.description.chars().any(char::is_control)
            || self
                .code
                .chars()
                .any(|c| c.is_control() && !matches!(c, '\n' | '\t'))
        {
            return Err(io::Error::other(
                "Expected a one-line description (1–512 bytes) and a Rust body (1–32768 bytes) without terminal control characters",
            ));
        }
        if !(1..=16).contains(&self.examples.len())
            || self.examples.iter().any(|e| e.answers.len() > 6)
        {
            return Err(io::Error::other(
                "Supply 1–16 examples, each with at most six worker replies",
            ));
        }
        let description = &self.description;
        let code = &self.code;
        let manifest = format!(
            r#"[package]
name = "rig-workflow-{name}"
version = "0.1.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
rig-basics = {{ version = "={VERSION}", default-features = false }}
rig-harness = "={VERSION}"
serde_json = "1"
"#
        );
        let library = format!(
            r#"use rig_basics::workflow::Workflow;
use rig_harness::prelude::{{App, Plugin}};
use serde_json::Value;

#[derive(Default)]
pub struct WorkflowPlugin;

impl Plugin for WorkflowPlugin {{
    fn build(&self, app: &mut App) {{
        rig_basics::workflow_writer::install(app, "{name}", "{revision}", {description:?}, run);
    }}
}}

pub async fn run(team: Workflow, input: Value) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {{
    #[allow(unused_imports)]
    use {{rig_basics::workflow::{{AcceptedReport, zip}}, serde_json::json}};
{code}
}}
"#
        );
        let main = format!(
            r#"fn main() -> Result<(), Box<dyn std::error::Error>> {{
    let cases = serde_json::from_reader(std::io::stdin().lock())?;
    let trace = rig_basics::workflow::probe(rig_basics::workflow_writer::LIMITS, cases, rig_workflow_{name}::run);
    serde_json::to_writer(std::io::stdout().lock(), &trace)?;
    Ok(())
}}
"#
        );
        Ok(Package {
            name: name.clone(),
            revision,
            sources: workflow::Sources {
                manifest,
                library,
                main,
            },
        })
    }
}

impl Package {
    pub fn write(&self, home: &Home) -> io::Result<()> {
        let dir = workflow::directory(home, &self.name, &self.revision)?;
        let parent = dir
            .parent()
            .ok_or_else(|| io::Error::other("Missing workflow parent"))?;
        fs::create_dir_all(parent)?;
        fs::create_dir(&std::fs::DirBuilder::new(), &dir)?;
        self.sources.write(&dir)
    }

    pub fn digest(&self) -> String {
        content_hash(&self.sources.encode(&[])).0
    }

    pub fn verify(&self, home: &Home) -> io::Result<()> {
        self.sources
            .verify(&workflow::directory(home, &self.name, &self.revision)?)
    }

    pub fn preview(&self) -> String {
        let mut text = format!(
            "{} revision {} · SHA-256 {}\nNative Rust, not sandboxed. Six joined calls, two concurrent, workers limited to read. The Rust itself has process permissions.\n",
            self.name,
            self.revision,
            self.digest()
        );
        for (file, contents) in self.sources.files() {
            text.push_str(&format!("\n{file}\n{contents}"));
        }
        text
    }
}

pub(super) fn base(file: &config::SettingsFile) -> String {
    content_hash(file.document.to_string().as_bytes()).0
}
