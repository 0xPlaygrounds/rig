//! Other coding agents' programs as model providers. [`BridgePlugin`] files
//! the models of each installed harness (Claude Code, Grok Build,
//! Antigravity, Codex, Meta AI Muse, GitHub Copilot CLI) in the catalog under
//! a vendor of its own, so `--model claude-code/<id>` answers through the
//! `claude` program and its sign-in instead of an API key.
//!
//! A harness is run for inference alone: without its own tools,
//! instructions, memory, skills or extensions. It gets Rig's system prompt
//! and reaches Rig's tools through one MCP server the plugin serves on
//! loopback. A tool the model calls is run by Rig like any model's tool
//! call, so approvals, the transcript and replay see it.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_bridge::BridgePlugin);
//! ```

#[cfg(target_family = "wasm")]
compile_error!("rig-bridge runs other agents' programs: it needs a native target");

#[cfg(not(target_family = "wasm"))]
mod acp;
#[cfg(not(target_family = "wasm"))]
mod antigravity;
#[cfg(not(target_family = "wasm"))]
mod claude;
#[cfg(not(target_family = "wasm"))]
mod codex;
#[cfg(not(target_family = "wasm"))]
mod commands;
#[cfg(not(target_family = "wasm"))]
mod copilot;
#[cfg(not(target_family = "wasm"))]
mod grok;
#[cfg(not(target_family = "wasm"))]
mod harness;
#[cfg(not(target_family = "wasm"))]
mod mcp;
#[cfg(not(target_family = "wasm"))]
mod muse;
#[cfg(not(target_family = "wasm"))]
mod rpc;
#[cfg(not(target_family = "wasm"))]
mod saved;
#[cfg(not(target_family = "wasm"))]
mod session;
#[cfg(all(test, not(target_family = "wasm")))]
mod tests;

#[cfg(not(target_family = "wasm"))]
pub use plugin::BridgeSettings;

/// Adds the models of the harnesses in [`BridgeSettings`].
#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
pub struct BridgePlugin;

#[cfg(not(target_family = "wasm"))]
mod plugin {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use rig_harness::prelude::*;
    use rig_harness::rig_core::catalog::{Catalog, ModelSpec, ReasoningSupport, Transport};
    use rig_harness::rig_core::completion::Effort;
    use rig_harness::rig_core::providers::anthropic;
    use rig_harness::rig_core::providers::registry::{ConnectError, ProviderId};
    use rig_harness::rig_core::serve::ErasedHandler;
    use serde::Deserialize;

    use tokio::sync::mpsc;

    use crate::BridgePlugin;
    use crate::acp::Acp;
    use crate::commands::{BridgeHandle, BridgeSignal, HarnessEntry};
    use crate::harness::{Harness, Listed, Vendor, listed_reasoning, run_cli_probe};
    use crate::session::{Bridge, Model, reap_stale_dirs};

    /// How long a program has to list its models as the agent starts.
    const LISTING: Duration = Duration::from_secs(5);

    /// `[bridge]` in `settings.toml`.
    #[derive(Resource, Deserialize, Debug, Clone)]
    #[serde(default, deny_unknown_fields)]
    pub struct BridgeSettings {
        /// The Claude Code program: a name on `PATH` or a path.
        pub claude: PathBuf,
        /// The Grok Build program.
        pub grok: PathBuf,
        /// The Antigravity program.
        pub antigravity: PathBuf,
        /// When Antigravity compacts a conversation, as its
        /// `AGY_CLI_AUTO_COMPACT_OVERRIDE` takes it: tokens (`700000`, `800K`)
        /// or a share of the model's context window (`90%`). Empty leaves
        /// Antigravity's own default.
        pub antigravity_compact_at: String,
        /// The Codex program.
        pub codex: PathBuf,
        /// The Meta AI Muse program.
        pub muse: PathBuf,
        /// The GitHub Copilot CLI program.
        pub copilot: PathBuf,
        /// How many harness processes may wait for their conversation's
        /// next request. The one unused longest ends first; its
        /// conversation starts a new one when it goes on.
        pub sessions: usize,
    }

    impl Default for BridgeSettings {
        fn default() -> Self {
            Self {
                claude: "claude".into(),
                grok: "grok".into(),
                antigravity: "agy".into(),
                antigravity_compact_at: "90%".to_owned(),
                codex: "codex".into(),
                muse: "muse".into(),
                copilot: "copilot".into(),
                sessions: 8,
            }
        }
    }

    impl Plugin for BridgePlugin {
        fn build(&self, app: &mut App) {
            app.add_setting::<BridgeSettings>("bridge");
        }

        /// Files the models once every plugin's `build` ran, so the process
        /// launcher and tokio runtime the harnesses run with exist.
        fn finish(&self, app: &mut App) {
            let (bridge, processes, entries, signal_tx, signal_rx) = {
                let world = app.world_mut();
                let settings = world.get_resource_or_init::<BridgeSettings>().clone();
                let Some(runtime) = world.get_resource::<TokioRuntime>().cloned() else {
                    return;
                };
                let processes = world.get_resource_or_init::<Processes>().clone();
                let project = world
                    .get_resource::<ProjectRoot>()
                    .map(|root| root.0.clone());
                let home = RigHome::of(world);
                let scratch_root = home.root().join("run").join("bridge");
                reap_stale_dirs(&scratch_root);
                let _ = std::fs::create_dir_all(&scratch_root);
                // Where each conversation's directory is kept.
                let kept_root = home.root().join("bridge");
                crate::saved::reap(&kept_root);

                let (signal_tx, signal_rx) = mpsc::unbounded_channel::<BridgeSignal>();
                let bridge = Arc::new(
                    Bridge::new(
                        runtime.0,
                        processes.clone(),
                        settings.sessions,
                        project,
                        scratch_root.clone(),
                        kept_root,
                    )
                    .with_signals(signal_tx.clone()),
                );

                // Discover installed harness model catalogs in parallel so startup
                // stays bounded by a single `LISTING` timeout.
                let cli_probes: [(&Path, &[&str]); 4] = [
                    (&settings.grok, &["models"]),
                    (&settings.antigravity, &["models"]),
                    (&settings.codex, &["debug", "models"]),
                    (&settings.muse, &["exec", "--list-models"]),
                ];
                let ([grok_out, agy_out, codex_out, muse_out], copilot_models) =
                    std::thread::scope(|scope| {
                        let handles = cli_probes.map(|(program, args)| {
                            scope.spawn(|| listing(&processes, program, args, &scratch_root))
                        });
                        let copilot_h = scope.spawn(|| {
                            installed(&settings.copilot)
                                .map(|program| {
                                    crate::copilot::discover_models(
                                        &processes,
                                        &program,
                                        &scratch_root,
                                        LISTING,
                                    )
                                })
                                .unwrap_or_default()
                        });
                        (
                            handles.map(|handle| handle.join().unwrap_or_default()),
                            copilot_h.join().unwrap_or_default(),
                        )
                    });

                let mut models = world.get_resource_or_init::<Models>();
                let listed = |ids: Vec<String>| ids.into_iter().map(Listed::id).collect::<Vec<_>>();
                let agy_models = crate::antigravity::models(&agy_out)
                    .into_iter()
                    .map(|(id, name)| Listed {
                        name: Some(name),
                        ..Listed::id(id)
                    })
                    .collect();
                let specs_for =
                    |catalog: &Catalog, vendor: Vendor, items: Vec<Listed>| -> Vec<ModelSpec> {
                        let Ok(pid) = ProviderId::declare(vendor.as_str()) else {
                            return Vec::new();
                        };
                        items
                            .into_iter()
                            .map(|item| spec(catalog, vendor, pid, item))
                            .collect()
                    };
                let catalog = models.0.catalog();
                let claude_ready: Vec<ModelSpec> = catalog
                    .iter()
                    .filter(|spec| spec.provider.vendor() == anthropic::PROVIDER_NAME)
                    .cloned()
                    .map(|mut spec| {
                        spec.pricing = None;
                        spec.reasoning =
                            enrich_reasoning(Vendor::ClaudeCode, &spec.id, spec.reasoning);
                        spec
                    })
                    .collect();
                let grok_specs = specs_for(
                    catalog,
                    Vendor::GrokBuild,
                    listed(crate::grok::models(&grok_out)),
                );
                let agy_specs = specs_for(catalog, Vendor::Antigravity, agy_models);
                let codex_built = crate::codex::Codex::new(&codex_out).map(|(codex, list)| {
                    let specs = specs_for(catalog, Vendor::Codex, list);
                    (Arc::new(codex) as Arc<dyn Harness>, specs)
                });
                let muse_specs = specs_for(
                    catalog,
                    Vendor::Muse,
                    listed(crate::muse::models(&muse_out)),
                );
                let copilot_specs = specs_for(catalog, Vendor::Copilot, copilot_models);
                let vendors: [(Vendor, &Path, Option<(Arc<dyn Harness>, Vec<ModelSpec>)>); 6] = [
                    (
                        Vendor::ClaudeCode,
                        &settings.claude,
                        Some((Arc::new(crate::claude::Claude), claude_ready)),
                    ),
                    (
                        Vendor::GrokBuild,
                        &settings.grok,
                        Some((Arc::new(Acp(Arc::new(crate::grok::Grok))), grok_specs)),
                    ),
                    (
                        Vendor::Antigravity,
                        &settings.antigravity,
                        Some((
                            Arc::new(Acp(Arc::new(crate::antigravity::Antigravity {
                                compact_at: settings.antigravity_compact_at.clone(),
                            }))),
                            agy_specs,
                        )),
                    ),
                    (Vendor::Codex, &settings.codex, codex_built),
                    (
                        Vendor::Muse,
                        &settings.muse,
                        Some((Arc::new(crate::muse::Muse), muse_specs)),
                    ),
                    (
                        Vendor::Copilot,
                        &settings.copilot,
                        Some((
                            Arc::new(Acp(Arc::new(crate::copilot::Copilot))),
                            copilot_specs,
                        )),
                    ),
                ];
                let entries: Vec<HarnessEntry> = vendors
                    .into_iter()
                    .map(|(vendor, program, built)| {
                        let model_count = built
                            .and_then(|(harness, specs)| {
                                let pid = ProviderId::declare(vendor.as_str()).ok()?;
                                let count = specs.len();
                                if count > 0 {
                                    for mut spec in specs {
                                        spec.provider = pid;
                                        models.0.catalog_mut().insert(spec);
                                    }
                                    models.0.provide(
                                        pid,
                                        Provider {
                                            bridge: bridge.clone(),
                                            harness,
                                            program: program.to_path_buf(),
                                            vendor,
                                        },
                                    );
                                }
                                Some(count)
                            })
                            .unwrap_or(0);
                        HarnessEntry {
                            vendor,
                            program: installed(program),
                            model_count,
                        }
                    })
                    .collect();
                (bridge, processes, entries, signal_tx, signal_rx)
            };

            let handle = BridgeHandle {
                bridge,
                processes,
                installed: entries,
                signals: signal_tx,
            };
            crate::commands::register(app, handle, signal_rx);
        }
    }

    /// The spec of `item`, a model `vendor`'s program lists, filed under
    /// `pid` with its reasoning and limits enriched.
    pub(super) fn spec(
        catalog: &Catalog,
        vendor: Vendor,
        pid: ProviderId,
        item: Listed,
    ) -> ModelSpec {
        let Listed {
            id,
            name,
            context_window,
            reasoning,
        } = item;
        let reasoning = enrich_reasoning(vendor, &id, reasoning);
        let mut spec = ModelSpec::new(pid, id)
            .with_tools(true)
            .with_reasoning(reasoning);
        spec.display_name = name.unwrap_or(spec.display_name);
        spec.context_window = context_window;
        enrich_limits(catalog, vendor, spec)
    }

    /// What `program` prints when run with `args`; nothing when it is not
    /// installed, fails to start or takes too long. Runs in `scratch_root` so
    /// discovery never inspects the workspace or trips CLIs (like `muse`) that
    /// reject a `TMPDIR` located inside their working directory.
    fn listing(
        processes: &Processes,
        program: &Path,
        args: &[&str],
        scratch_root: &Path,
    ) -> String {
        let Some(program) = installed(program) else {
            return String::new();
        };
        run_cli_probe(processes, &program, args, &[], Some(scratch_root), LISTING)
            .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
            .unwrap_or_default()
    }

    /// How a harness's models are reached.
    struct Provider {
        bridge: Arc<Bridge>,
        harness: Arc<dyn Harness>,
        program: PathBuf,
        vendor: Vendor,
    }

    impl rig_harness::rig_core::catalog::Provide for Provider {
        /// A model of the harness. A program that is not installed refuses
        /// it, so pickers leave its models out.
        fn handler(
            &self,
            spec: &ModelSpec,
            _catalog: &Catalog,
            _transport: &Transport,
        ) -> Result<ErasedHandler, ConnectError> {
            let program = installed(&self.program).ok_or_else(|| {
                ConnectError::Provider(format!("`{}` is not installed", self.program.display()))
            })?;
            Ok(ErasedHandler::new(Model {
                bridge: self.bridge.clone(),
                harness: self.harness.clone(),
                program,
                vendor: self.vendor,
                model: spec.id.to_string(),
                context_limit: spec.input_limit(),
            }))
        }
    }

    /// `(context_window, max_input_tokens, max_output_tokens)`.
    type Limits = (Option<u32>, Option<u32>, Option<u32>);

    /// Normalizes or populates reasoning effort capabilities for bridged
    /// models so `/effort` offers the levels each harness actually takes.
    pub(super) fn enrich_reasoning(
        vendor: Vendor,
        id: &str,
        current: ReasoningSupport,
    ) -> ReasoningSupport {
        match vendor {
            Vendor::ClaudeCode => {
                // `claude --effort` accepts effort levels only (no budgets or `off`).
                let default = current.default_effort();
                let levels = match current {
                    ReasoningSupport::Listed { levels, .. } if !levels.is_empty() => levels,
                    _ => vec![
                        Effort::Low,
                        Effort::Medium,
                        Effort::High,
                        Effort::XHigh,
                        Effort::Max,
                    ],
                };
                listed_reasoning(levels, default)
            }
            Vendor::Codex | Vendor::Copilot => current,
            Vendor::GrokBuild => {
                let mut levels = vec![Effort::Low, Effort::Medium, Effort::High];
                if id != "grok-4.5" {
                    levels.push(Effort::XHigh);
                }
                listed_reasoning(levels, Some(Effort::High))
            }
            Vendor::Muse => listed_reasoning(
                vec![
                    Effort::Minimal,
                    Effort::Low,
                    Effort::Medium,
                    Effort::High,
                    Effort::XHigh,
                    Effort::Max,
                ],
                Some(Effort::High),
            ),
            Vendor::Antigravity => {
                // Antigravity encodes effort in the model id itself (`-low`, `-high`, ...).
                let default = [
                    ("-xhigh", Effort::XHigh),
                    ("-high", Effort::High),
                    ("-medium", Effort::Medium),
                    ("-low", Effort::Low),
                ]
                .into_iter()
                .find_map(|(suffix, effort)| id.ends_with(suffix).then_some(effort));
                listed_reasoning(Vec::new(), default)
            }
        }
    }

    /// Populates missing context/token limits for bridged models from Rig's
    /// catalog and verified harness defaults so the status meter, `/usage`,
    /// and compaction know the model's context window.
    pub(super) fn enrich_limits(
        catalog: &Catalog,
        vendor: Vendor,
        mut spec: ModelSpec,
    ) -> ModelSpec {
        spec.pricing = None;
        if spec.input_limit().is_some() {
            return spec;
        }
        if let Some((window, max_in, max_out)) = lookup_limits(catalog, vendor, &spec.id) {
            spec.context_window = spec.context_window.or(window);
            spec.max_input_tokens = spec.max_input_tokens.or(max_in);
            spec.max_output_tokens = spec.max_output_tokens.or(max_out);
        }
        spec
    }

    fn catalog_limits(catalog: &Catalog, vendor: &str, id: &str) -> Option<Limits> {
        let found = catalog
            .iter()
            .find(|spec| spec.provider.vendor() == vendor && spec.id == id)?;
        (found.context_window.is_some() || found.max_input_tokens.is_some()).then_some((
            found.context_window,
            found.max_input_tokens,
            found.max_output_tokens,
        ))
    }

    fn lookup_limits(catalog: &Catalog, vendor: Vendor, id: &str) -> Option<Limits> {
        match vendor {
            Vendor::ClaudeCode | Vendor::Codex => None,
            Vendor::Copilot => catalog_limits(catalog, "copilot", id),
            Vendor::GrokBuild => {
                let mut prefix = id;
                loop {
                    if let Some(limits) = catalog_limits(catalog, "xai", prefix) {
                        return Some(limits);
                    }
                    prefix = prefix.rsplit_once('-')?.0;
                }
            }
            Vendor::Antigravity => {
                let base = ["-xhigh", "-high", "-medium", "-low"]
                    .into_iter()
                    .find_map(|suffix| id.strip_suffix(suffix))
                    .unwrap_or(id);
                ["gcp.gemini", "anthropic", "openai", "openrouter"]
                    .into_iter()
                    .find_map(|source| catalog_limits(catalog, source, base))
                    .or_else(|| catalog_limits(catalog, "openrouter", &format!("openai/{base}")))
                    .or_else(|| {
                        base.starts_with("gemini-pro-orchestrator").then_some((
                            Some(1_048_576),
                            None,
                            None,
                        ))
                    })
            }
            Vendor::Muse => ["opencode", "venice", "ollama"]
                .into_iter()
                .find_map(|source| catalog_limits(catalog, source, id))
                .or_else(|| {
                    let base = ["-full-1.0", "-full", "-1.0"]
                        .into_iter()
                        .find_map(|suffix| id.strip_suffix(suffix))
                        .unwrap_or(id);
                    catalog_limits(catalog, "openrouter", &format!("meta/{base}"))
                }),
        }
    }

    /// Expands a leading `~/` against `HOME` when present.
    pub(super) fn expand_home(program: &Path) -> PathBuf {
        expand_home_with(program, std::env::var_os("HOME").as_deref())
    }

    pub(super) fn expand_home_with(program: &Path, home: Option<&std::ffi::OsStr>) -> PathBuf {
        let Some(rest) = program
            .strip_prefix("~")
            .ok()
            .filter(|p| p != &Path::new(""))
        else {
            return program.to_path_buf();
        };
        home.filter(|h| !h.is_empty())
            .map(|home| PathBuf::from(home).join(rest))
            .unwrap_or_else(|| program.to_path_buf())
    }

    /// The file `program` names: itself when it is a path (expanding a leading
    /// `~/`), or else the first of that name on `PATH`.
    fn installed(program: &Path) -> Option<PathBuf> {
        let expanded = expand_home(program);
        if expanded.components().count() > 1 {
            return expanded.is_file().then_some(expanded);
        }
        let path = std::env::var_os("PATH")?;
        std::env::split_paths(&path)
            .map(|dir| dir.join(&expanded))
            .find(|candidate| candidate.is_file())
    }
}
