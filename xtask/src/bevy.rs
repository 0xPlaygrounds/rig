//! Bevy dependencies use exactly the launcher's [`BEVY_VERSION`] and crates.io
//! sources. A Bevy plugin links only against the one Bevy version of its app.
//! The library crates and the launcher link no Bevy at all.

use rig_harness_protocol::BEVY_VERSION;
use serde_json::Value;

const CRATES_IO: &str = "registry+https://github.com/rust-lang/crates.io-index";

#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error("invalid Cargo metadata: {0}")]
    Metadata(&'static str),
    #[error("{0} must depend on Bevy from crates.io: {1}")]
    Source(String, String),
    #[error("{0} must declare {1} with requirement ={BEVY_VERSION}, got {2}")]
    Requirement(String, String, String),
    #[error("{0} must not depend on Bevy, but its normal dependencies reach {1}")]
    Linked(&'static str, String),
}

/// The packages whose normal dependency graph holds no Bevy crate: the
/// library a program links (the `rig` facade with default features included)
/// and the launcher, which talks to its Bevy host only through the protocol.
const BEVY_FREE: [&str; 8] = [
    "rig",
    "rig-core",
    "rig-agent",
    "rig-memory",
    "rig-cassette",
    "rig-tools",
    "rig-http",
    "rig-cli",
];

/// Fails if a [`BEVY_FREE`] package reaches a `bevy*` crate through normal
/// dependencies. Cargo's resolve unifies the workspace members' default
/// features, a superset of each package's own, so a pass here holds for each
/// package built alone.
pub(crate) fn check_free(metadata: &Value) -> Result<(), Error> {
    let packages = metadata["packages"]
        .as_array()
        .ok_or(Error::Metadata("packages"))?;
    let nodes = metadata
        .pointer("/resolve/nodes")
        .and_then(Value::as_array)
        .ok_or(Error::Metadata("resolve nodes"))?;
    let name_of = |id: &Value| {
        packages
            .iter()
            .find(|package| &package["id"] == id)
            .and_then(|package| package["name"].as_str())
    };
    let members = metadata["workspace_members"]
        .as_array()
        .ok_or(Error::Metadata("workspace_members"))?;
    for root in BEVY_FREE {
        let start = members
            .iter()
            .find(|id| name_of(id) == Some(root))
            .ok_or(Error::Metadata("a Bevy-free package is not a member"))?;
        let mut seen = vec![start];
        let mut stack = vec![start];
        while let Some(id) = stack.pop() {
            let node = nodes
                .iter()
                .find(|node| &node["id"] == id)
                .ok_or(Error::Metadata("package missing from resolve"))?;
            for dependency in node["deps"].as_array().into_iter().flatten() {
                let normal = dependency["dep_kinds"]
                    .as_array()
                    .is_some_and(|kinds| kinds.iter().any(|kind| kind["kind"].is_null()));
                let id = &dependency["pkg"];
                if !normal || seen.contains(&id) {
                    continue;
                }
                let name = name_of(id).ok_or(Error::Metadata("dependency name"))?;
                if name.starts_with("bevy") {
                    return Err(Error::Linked(root, name.into()));
                }
                seen.push(id);
                stack.push(id);
            }
        }
    }
    Ok(())
}

pub(crate) fn check(metadata: &Value) -> Result<(), Error> {
    let packages = metadata["packages"]
        .as_array()
        .ok_or(Error::Metadata("packages"))?;
    let members = metadata["workspace_members"]
        .as_array()
        .ok_or(Error::Metadata("workspace_members"))?;
    let mut found = false;
    for package in packages {
        let name = package["name"]
            .as_str()
            .ok_or(Error::Metadata("package name"))?;
        if name.starts_with("bevy_") {
            found = true;
            if package["source"].as_str() != Some(CRATES_IO) {
                return Err(Error::Source(name.into(), package["source"].to_string()));
            }
        }
        let is_member = members.contains(&package["id"]);
        for dependency in package["dependencies"]
            .as_array()
            .ok_or(Error::Metadata("dependencies"))?
        {
            let dependency_name = dependency["name"]
                .as_str()
                .ok_or(Error::Metadata("dependency name"))?;
            if dependency_name == "bevy" || dependency_name.starts_with("bevy_") {
                if dependency["source"].as_str() != Some(CRATES_IO) {
                    return Err(Error::Source(name.into(), dependency_name.into()));
                }
                // Cargo expands workspace inheritance and normalizes bare
                // version strings to caret requirements in this field.
                let pin = dependency["req"].as_str().and_then(|r| r.strip_prefix('='));
                if is_member && pin != Some(BEVY_VERSION) {
                    return Err(Error::Requirement(
                        name.into(),
                        dependency_name.into(),
                        dependency["req"].to_string(),
                    ));
                }
            }
        }
    }
    if !found {
        return Err(Error::Metadata("no resolved Bevy package"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
