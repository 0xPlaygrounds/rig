//! One private workflow build that only its approving child can hand to this launcher.

use std::error::Error;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::io;
use std::path::PathBuf;

use rig_harness_protocol::config;
use rig_harness_protocol::workflow::{self, Sources, trial};

use super::{BuildRef, Home, Launch, Role, RunDir, SessionId, fs, held, starts_a_program, stop};

// Both ends run the same launcher. This is an optimistic concurrency
// stamp, not an authentication token or an on-disk settings format.
pub(crate) fn settings_stamp(settings: &str) -> String {
    BuildHasherDefault::<DefaultHasher>::default()
        .hash_one(settings)
        .to_string()
}

pub(super) struct WorkflowTrial {
    pub id: SessionId,
    dir: PathBuf,
    input: Sources,
    name: String,
    revision: SessionId,
    settings: String,
    decision: Option<bool>,
}

impl WorkflowTrial {
    /// A nonce is considered once, when the child it names has exited.
    pub fn take(
        launch: &Launch,
        run: &RunDir,
        session: &SessionId,
        child: &SessionId,
    ) -> Result<Option<(BuildRef, Self)>, Box<dyn Error>> {
        let request = workflow::reload_request(run, child);
        let Some(id) = fs::optional(fs::read_to_string(&request))
            .map_err(|error| io::Error::new(error.kind(), "Cannot read workflow reload request"))?
        else {
            return Ok(None);
        };
        fs::remove_file(request).map_err(|error| {
            io::Error::new(error.kind(), "Cannot claim workflow reload request")
        })?;
        let id = id
            .parse::<SessionId>()
            .map_err(|_| "Invalid workflow attempt ID")?;
        let dir = workflow::attempt_dir(run, &id);
        let binary = dir.join(trial::BINARY);
        let (input, [owner_session, name, revision, settings]) = Sources::decode(fs::open(
            std::fs::File::options().read(true),
            dir.join(trial::INPUT),
        )?)?;
        if session.as_str() != owner_session {
            return Err("workflow trial belongs to another session".into());
        }
        let next = Self {
            id,
            dir,
            input,
            name,
            revision: revision
                .parse()
                .map_err(|_| "Invalid workflow revision ID")?,
            settings,
            decision: None,
        };
        for name in [trial::VOTE, trial::RESULT] {
            if fs::optional(fs::symlink_metadata(next.dir.join(name)))?.is_some() {
                return Err("Workflow trial already has a startup decision".into());
            }
        }
        if !starts_a_program(&binary)? {
            return Err("workflow trial is not an executable".into());
        }
        let executable = held(run)?;
        fs::rename(binary, &executable)?;
        Ok(Some((
            BuildRef::new(launch, executable, Role::Proven),
            next,
        )))
    }

    /// Only a running, ready candidate that votes may modify settings. The
    /// result file acknowledges the decision; it is not the commit point.
    pub fn poll(&mut self, home: &Home) -> bool {
        if let Some(accepted) = self.decision {
            return accepted;
        }
        let result = match fs::optional(fs::read(self.dir.join(trial::VOTE))) {
            Ok(None) => return false,
            Ok(Some(vote)) if vote == b"accept" => self.commit(home),
            Ok(Some(_)) => Err("invalid workflow trial vote".into()),
            Err(error) => Err(error.into()),
        };
        let accepted = result.is_ok();
        self.decision = Some(accepted);
        let reply = result
            .err()
            .map_or_else(String::new, |error| error.to_string());
        if let Err(error) = fs::replace(&self.dir.join(trial::RESULT), reply.as_bytes()) {
            if accepted {
                eprintln!(
                    "Workflow {} revision {} installed, not resumed: cannot acknowledge the install: {error}",
                    self.name, self.revision
                );
            } else {
                eprintln!(
                    "Cannot activate workflow: {reply}; cannot acknowledge rejection: {error}"
                );
            }
        }
        accepted
    }

    fn commit(&self, home: &Home) -> Result<(), Box<dyn Error>> {
        config::try_edit(&home.settings(), |file| -> Result<_, InstallError> {
            if settings_stamp(&file.document.to_string()) != self.settings {
                return Err(InstallError::Settings("Settings changed during activation"));
            }
            self.input
                .verify(&workflow::directory(home, &self.name, &self.revision)?)?;
            workflow::select(file, home, &self.name, &self.revision)
                .map_err(|_| InstallError::Settings("Settings cannot select the workflow"))?;
            if stop::heard().is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Workflow trial interrupted",
                )
                .into());
            }
            Ok((true, ()))
        })?;
        Ok(())
    }
}

impl Drop for WorkflowTrial {
    fn drop(&mut self) {
        fs::optional(fs::remove_dir_all(&self.dir)).ok();
    }
}

#[derive(Debug)]
enum InstallError {
    Io(io::Error),
    Settings(&'static str),
}

impl From<config::Error> for InstallError {
    fn from(error: config::Error) -> Self {
        match error {
            config::Error::Io(message) => Self::Io(io::Error::other(message)),
            _ => Self::Settings("Cannot read settings for workflow activation"),
        }
    }
}

impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => error.fmt(f),
            Self::Settings(message) => f.write_str(message),
        }
    }
}

impl Error for InstallError {}

impl From<io::Error> for InstallError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}
