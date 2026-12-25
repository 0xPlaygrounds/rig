//! `/bridge` commands (`status`, `usage`, `reset`, `prune`) and background signals.
//!
//! `/bridge status` and `/bridge reset` read shared [`Bridge`] state directly.
//! `/bridge usage` probes each installed harness's official quota interface in
//! parallel with a short timeout. Background signals also synchronize runtime
//! context windows onto active agent [`Connection`]s.

use std::collections::HashSet;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::http::{HeaderValue, Request, StatusCode, header};
use bevy_ecs::message::Messages;
use rig_harness::prelude::*;
use rig_harness::rig_core::catalog::ModelSpec;
use rig_harness::rig_core::completion::ContextUse;
use rig_harness::rig_core::http_client::{self, DynHttpClient, HttpClientExt};
use rig_harness::rig_core::providers::registry::ProviderId;
use rig_harness::rig_ecs::model::ReportedWindow;
use rig_harness::rig_ecs::stage::AgentLoop;
use rig_harness::rig_ecs::tasks::Wake;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::bridge::harness::{Vendor, run_cli_probe};
use crate::bridge::rpc;
use crate::bridge::saved::SessionDir;
use crate::bridge::session::{Bridge, VendorStats};

#[cfg(test)]
mod tests;

/// Per-harness timeout for `/bridge usage` probes.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Background bridge signal drained on Bevy's `Update` schedule.
pub(crate) enum BridgeSignal {
    /// A notice for Rig's UI feed, optionally releasing a [`KeepRunning`] entity.
    Notice {
        notice: Notice,
        release: Option<Entity>,
    },
    /// An authoritative runtime context window reported by a harness.
    Window {
        vendor: Vendor,
        model: String,
        limit: u32,
    },
}

/// Shared handle held as a Bevy resource for `/bridge` commands.
#[derive(Resource, Clone)]
pub(crate) struct BridgeHandle {
    pub bridge: Arc<Bridge>,
    pub installed: Vec<HarnessEntry>,
}

/// One configured harness and its resolved executable path, if installed.
#[derive(Clone, Debug)]
pub(crate) struct HarnessEntry {
    pub vendor: Vendor,
    pub program: Option<PathBuf>,
    pub model_count: usize,
}

/// Receiver drained into Rig's UI, catalog, and active [`Connection`]s each frame.
#[derive(Resource)]
pub(crate) struct SignalInbox {
    rx: mpsc::UnboundedReceiver<BridgeSignal>,
    /// Agents whose `Connection` window was updated mid-turn and need one
    /// `Connection` refresh once `LastUsage` settles (clearing any stale
    /// `InputLimit` written from the call's pre-turn `SentTo` snapshot).
    pending_refresh: HashSet<Entity>,
}

impl SignalInbox {
    pub(crate) fn new(rx: mpsc::UnboundedReceiver<BridgeSignal>) -> Self {
        Self {
            rx,
            pending_refresh: HashSet::new(),
        }
    }
}

fn with_window(spec: &ModelSpec, limit: u32) -> Option<ModelSpec> {
    (spec.input_limit() != Some(limit)).then(|| {
        spec.clone()
            .with_context_window(limit)
            .with_max_input_tokens(limit)
    })
}

/// Drains queued bridge signals into notices, the model catalog, and active
/// agent connections.
pub(crate) fn drain_signals(
    inbox: Option<ResMut<SignalInbox>>,
    mut notices: Option<MessageWriter<Notice>>,
    mut models: Option<ResMut<Models>>,
    wake: Option<Res<Wake>>,
    updated_usage: Query<(Entity, &Connection), Changed<LastUsage>>,
    agents: Query<(Entity, &Connection)>,
    mut commands: Commands,
) {
    let Some(mut inbox) = inbox else {
        return;
    };
    // Run before draining new signals so `conn.spec` already holds the
    // updated window from an earlier frame rather than a stale pre-command value.
    for (entity, conn) in &updated_usage {
        if inbox.pending_refresh.remove(&entity) {
            commands.entity(entity).insert(conn.clone());
        }
    }
    while let Ok(signal) = inbox.rx.try_recv() {
        match signal {
            BridgeSignal::Notice { notice, release } => {
                if let Some(notices) = notices.as_mut() {
                    notices.write(notice);
                }
                if let Some(holder) = release {
                    commands.entity(holder).try_despawn();
                    if let Some(wake) = wake.as_deref() {
                        wake.wake();
                    }
                }
            }
            BridgeSignal::Window {
                vendor,
                model,
                limit,
            } => {
                if let Some(models) = models.as_deref_mut()
                    && let Ok(pid) = ProviderId::declare(vendor.as_str())
                    && let Some(spec) = models.0.catalog().get_exact(pid, &model)
                    && let Some(spec) = with_window(spec, limit)
                {
                    models.0.catalog_mut().insert(spec);
                }
                for (entity, conn) in &agents {
                    if conn.spec.provider.vendor() == vendor.as_str()
                        && conn.spec.id == model
                        && let Some(spec) = with_window(&conn.spec, limit)
                    {
                        commands.entity(entity).insert((
                            Connection {
                                spec: Arc::new(spec),
                                handler: conn.handler.clone(),
                            },
                            ReportedWindow {
                                vendor: vendor.as_str().to_owned(),
                                model: model.clone(),
                                limit,
                            },
                        ));
                        inbox.pending_refresh.insert(entity);
                    }
                }
            }
        }
    }
}

/// Dispatches `/bridge [status | usage | reset | prune]`.
pub(crate) fn command(
    In(args): In<CommandArgs>,
    handle: Option<Res<BridgeHandle>>,
    models: Option<Res<Models>>,
    wake: Option<Res<Wake>>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let Some(handle) = handle else {
        notices.write(Notice::warn(args.agent, "Bridge plugin is not active."));
        return;
    };
    let notice = match args.args.split_whitespace().next().unwrap_or("status") {
        "status" => Notice::info(args.agent, format_status(&handle)),
        "reset" => {
            let text = match handle.bridge.reset() {
                0 => "No warm bridge sessions were running.".to_owned(),
                1 => "Stopped 1 warm bridge session.".to_owned(),
                n => format!("Stopped {n} warm bridge sessions."),
            };
            Notice::info(args.agent, text)
        }
        subcommand @ ("usage" | "prune") => {
            let usage = subcommand == "usage";
            let http = models
                .filter(|_| usage)
                .and_then(|models| models.0.transport().shared());
            // Keep headless runs alive until drain_signals delivers the reply.
            let holder = commands.spawn(KeepRunning).id();
            let handle = handle.into_inner().clone();
            let wake = wake.as_deref().cloned();
            std::thread::spawn(move || {
                let text = if usage {
                    collect_usage(&handle, http)
                } else {
                    match handle.bridge.prune() {
                        0 => "No idle saved bridge sessions to prune.".to_owned(),
                        1 => "Pruned 1 saved bridge session.".to_owned(),
                        n => format!("Pruned {n} saved bridge sessions."),
                    }
                };
                handle.bridge.signal(BridgeSignal::Notice {
                    notice: Notice::info(args.agent, text),
                    release: Some(holder),
                });
                if let Some(wake) = wake {
                    wake.wake();
                }
            });
            return;
        }
        other => Notice::warn(
            args.agent,
            format!(
                "Unknown `/bridge` subcommand `{other}`. Try `/bridge status`, `/bridge usage`, `/bridge reset`, or `/bridge prune`."
            ),
        ),
    };
    notices.write(notice);
}

/// Registers `/bridge` and the signal-draining system.
pub(crate) fn register(
    app: &mut App,
    handle: BridgeHandle,
    rx: mpsc::UnboundedReceiver<BridgeSignal>,
) {
    app.insert_resource(handle)
        .insert_resource(SignalInbox::new(rx))
        .add_command(
            "bridge",
            "Bridge status, subscription usage, reset, or prune: /bridge [status|usage|reset|prune]",
            command,
        );
    if app.world().contains_resource::<Messages<Notice>>() {
        app.add_systems(Update, drain_signals.after(AgentLoop));
    }
}

fn write_ctx(out: &mut String, tokens: Option<u64>, limit: Option<u32>) {
    if let Some(tokens) = tokens {
        let _ = write!(out, ", ctx {}", ContextUse { tokens, limit });
    }
}

fn format_status(handle: &BridgeHandle) -> String {
    let snap = handle.bridge.snapshot();
    let mut out = format!(
        "Bridge status ({} warm session(s), saved sessions: {})\n\n",
        snap.warm.len(),
        snap.kept_root.display()
    );
    for entry in &handle.installed {
        let _ = write!(out, "- {}: ", entry.vendor);
        if let Some(path) = &entry.program {
            let _ = write!(out, "{} ({} model(s))", path.display(), entry.model_count);
        } else {
            out.push_str("not installed");
        }
        if let Some(stats) = snap.vendors.get(&entry.vendor) {
            out.push_str(" | ");
            write_session_stats(&mut out, stats);
            if let Some(note) = &stats.last_note {
                let _ = write!(out, " | note: {note}");
            }
        }
        out.push('\n');
    }
    if !snap.warm.is_empty() {
        out.push_str("\nWarm sessions:\n");
        for warm in snap.warm {
            let _ = write!(out, "- {}/{}", warm.vendor, warm.model);
            if let Some(effort) = warm.effort {
                let _ = write!(out, " [{}]", effort.as_str());
            }
            let _ = write!(out, " ({} turn(s)", warm.turns);
            write_ctx(&mut out, warm.context_tokens, warm.context_limit);
            out.push_str(if warm.relists {
                ", relists)\n"
            } else {
                ", fixed-tools)\n"
            });
        }
    }
    out.push_str(
        "\nSubcommands: `/bridge status`, `/bridge usage`, `/bridge reset`, `/bridge prune`.",
    );
    out
}

fn write_session_stats(out: &mut String, stats: &VendorStats) {
    let _ = write!(out, "{} call(s), {} in", stats.calls, stats.input_tokens);
    if let Some(pct) = stats
        .cached_input_tokens
        .saturating_mul(100)
        .checked_div(stats.input_tokens)
    {
        let _ = write!(out, " ({pct}% cached)");
    }
    let _ = write!(out, " / {} out", stats.output_tokens);
    write_ctx(out, stats.last_context_tokens, stats.last_context_limit);
}

fn collect_usage(handle: &BridgeHandle, http: Option<DynHttpClient>) -> String {
    let stats = handle.bridge.vendor_stats();
    let mut out = String::from("Bridge subscription usage & session totals:\n");
    std::thread::scope(|scope| {
        let http = http.as_ref();
        let jobs: Vec<_> = handle
            .installed
            .iter()
            .map(|entry| {
                (
                    entry.vendor,
                    scope.spawn(move || probe_vendor_usage(handle, entry, http)),
                )
            })
            .collect();
        for (vendor, job) in jobs {
            let Ok(plan) = job.join() else { continue };
            let _ = write!(
                out,
                "\n- {} (`{vendor}`): {plan} | session: ",
                vendor.label()
            );
            if let Some(stats) = stats.get(&vendor) {
                write_session_stats(&mut out, stats);
            } else {
                out.push_str("0 calls this session");
            }
        }
    });
    out
}

fn probe_vendor_usage(
    handle: &BridgeHandle,
    entry: &HarnessEntry,
    http: Option<&DynHttpClient>,
) -> String {
    let Some(program) = &entry.program else {
        return "not installed".to_owned();
    };
    let processes = &handle.bridge.processes;
    let runtime = &handle.bridge.runtime;
    match entry.vendor {
        Vendor::ClaudeCode => probe_claude_usage(processes, program),
        Vendor::Codex => probe_codex_usage(processes, program, &handle.bridge.scratch_root),
        Vendor::Muse => probe_muse_usage(processes, program),
        Vendor::GrokBuild => probe_grok_usage(processes, runtime, http, program),
        Vendor::Antigravity => probe_antigravity_usage(runtime, http),
        Vendor::Copilot => probe_copilot_usage(processes),
    }
}

/// Runs one short-lived JSON-RPC usage probe and formats the response.
fn probe_rpc_usage(
    command: std::process::Command,
    requests: Vec<Value>,
    predicate: impl Fn(&Value) -> bool + Send + 'static,
    parse: fn(&Value) -> String,
) -> String {
    match rpc::probe(command, requests, PROBE_TIMEOUT, predicate) {
        Ok(msg) => parse(&msg),
        Err(why) => format!("unavailable ({why})"),
    }
}

/// Queries Claude Code's official `stream-json` `get_usage` control request.
fn probe_claude_usage(processes: &Processes, program: &Path) -> String {
    let mut command = processes.launcher().command(program);
    command.args([
        "--print",
        "--verbose",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--tools",
        "",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]);
    for name in crate::bridge::claude::INHERITED {
        command.env_remove(name);
    }
    let req = json!({
        "type": "control_request",
        "request_id": "rig-usage",
        "request": { "subtype": "get_usage" },
    });
    probe_rpc_usage(
        command,
        vec![req],
        |msg| {
            msg.get("type").and_then(Value::as_str) == Some("control_response")
                && msg.pointer("/response/request_id").and_then(Value::as_str) == Some("rig-usage")
        },
        parse_claude_usage,
    )
}

fn format_quota(
    header: Option<String>,
    windows: impl IntoIterator<Item = String>,
    empty: &str,
) -> String {
    let mut parts = header.into_iter().chain(windows);
    let Some(mut text) = parts.next() else {
        return empty.to_owned();
    };
    for part in parts {
        text.push_str(", ");
        text.push_str(&part);
    }
    text
}

fn plan_label(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(|plan| format!("plan {plan}"))
}

fn reset_iso(ts: Option<&str>) -> String {
    ts.map(|ts| format!(" (resets {})", short_iso(ts)))
        .unwrap_or_default()
}

fn reset_rel(secs: Option<u64>) -> String {
    secs.map(|s| format!(" (resets in {})", format_relative_secs(s)))
        .unwrap_or_default()
}

fn read_json(path: Option<PathBuf>) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path?).ok()?).ok()
}

/// Formats a Claude Code `control_response` for `get_usage`.
pub(crate) fn parse_claude_usage(msg: &Value) -> String {
    let Some(body) = msg.pointer("/response/response") else {
        return "unavailable (no usage response)".to_owned();
    };
    if body.get("rate_limits_available").and_then(Value::as_bool) != Some(true) {
        return "unavailable (no subscription limits reported)".to_owned();
    }
    let Some(limits) = body.get("rate_limits") else {
        return "unavailable".to_owned();
    };
    let windows = [
        ("five_hour", "5h"),
        ("seven_day", "weekly"),
        ("seven_day_opus", "opus weekly"),
        ("seven_day_sonnet", "sonnet weekly"),
    ]
    .into_iter()
    .filter_map(|(key, label)| {
        let win = limits.get(key)?;
        let pct = win.get("utilization")?.as_f64()?;
        let reset = reset_iso(win.get("resets_at").and_then(Value::as_str));
        Some(format!("{label} {pct:.0}% used{reset}"))
    });
    format_quota(
        plan_label(body, "subscription_type"),
        windows,
        "unavailable (no active quota windows)",
    )
}

/// Queries Codex's official `codex app-server` `account/rateLimits/read` RPC.
fn probe_codex_usage(processes: &Processes, program: &Path, scratch_root: &Path) -> String {
    let Ok(dir) = SessionDir::create(scratch_root) else {
        return "unavailable (could not create probe dir)".to_owned();
    };
    let _ = crate::bridge::harness::link_auth(
        crate::bridge::codex::signed_in(),
        &dir.path().join("auth.json"),
    );
    let mut command = processes.launcher().command(program);
    command
        .current_dir(dir.path())
        .args([
            "app-server",
            "--disable",
            "daemon_auto_start",
            "-c",
            "analytics.enabled=false",
            "-c",
            "check_for_update_on_startup=false",
            "-c",
            "thread_unload_delay_secs=0",
        ])
        .env("CODEX_HOME", dir.path())
        .env_remove("OPENAI_API_KEY")
        .env_remove("OPENAI_BASE_URL");
    let requests = vec![
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": { "clientInfo": { "name": "rig", "version": env!("CARGO_PKG_VERSION") }, "capabilities": {} },
        }),
        json!({ "method": "initialized" }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read", "params": {} }),
    ];
    probe_rpc_usage(
        command,
        requests,
        |msg| msg.get("id").and_then(Value::as_u64) == Some(2),
        parse_codex_usage,
    )
}

/// Formats a Codex `account/rateLimits/read` JSON-RPC response.
pub(crate) fn parse_codex_usage(msg: &Value) -> String {
    if let Some(err) = msg.pointer("/error/message").and_then(Value::as_str) {
        return format!("unavailable ({err})");
    }
    let Some(limits) = msg
        .pointer("/result/rateLimitsByLimitId/codex")
        .or_else(|| msg.pointer("/result/rateLimits"))
    else {
        return "unavailable (not signed in or no limits reported)".to_owned();
    };
    let windows = ["primary", "secondary"].into_iter().filter_map(|key| {
        let win = limits.get(key)?;
        let pct = win.get("usedPercent")?.as_f64()?;
        let label = match win.get("windowDurationMins").and_then(Value::as_u64) {
            Some(10080) => "weekly".to_owned(),
            Some(mins) if mins >= 60 && mins % 60 == 0 => format!("{}h", mins / 60),
            Some(mins) => format!("{mins}m"),
            None => key.to_owned(),
        };
        let reset = reset_rel(win.get("resetsAt").and_then(Value::as_u64));
        Some(format!("{label} {pct:.0}% used{reset}"))
    });
    format_quota(plan_label(limits, "planType"), windows, "unavailable")
}

/// Runs `program` with `args` and `extra_env`, parsing stdout as JSON within
/// `timeout`. Returns `Err(None)` when the executable cannot be found.
fn probe_cli_json(
    processes: &Processes,
    program: &Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
    timeout: Duration,
) -> Result<Value, Option<String>> {
    let output = run_cli_probe(processes, program, args, extra_env, None, timeout)
        .map_err(|why| why.map(str::to_owned))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Some(format!("{stdout} {stderr}")));
    }
    serde_json::from_str(&stdout).map_err(|_| Some("invalid response".to_owned()))
}

/// Queries Muse's official `muse usage --json` CLI output.
fn probe_muse_usage(processes: &Processes, program: &Path) -> String {
    match probe_cli_json(processes, program, &["usage", "--json"], &[], PROBE_TIMEOUT) {
        Ok(value) => parse_muse_usage(&value),
        Err(Some(why)) => format!("unavailable ({why})"),
        Err(None) => "not installed".to_owned(),
    }
}

/// Formats `muse usage --json`.
pub(crate) fn parse_muse_usage(value: &Value) -> String {
    let Some(allowance) = value.get("allowance").filter(|v| !v.is_null()) else {
        let reason = match value.get("reason").and_then(Value::as_str) {
            Some("server_sent_no_usage") => "no usage data yet in this window",
            Some(other) => other,
            None => "not signed in",
        };
        return format!("unavailable ({reason})");
    };
    let windows = ["window", "weekly"].into_iter().filter_map(|label| {
        let win = allowance.get(label)?;
        let pct = win.get("usedPercent")?.as_f64()?;
        let reset = reset_rel(
            win.get("resetsAtMs")
                .and_then(Value::as_u64)
                .map(|ms| ms / 1000),
        );
        Some(format!("{label} {pct:.0}% used{reset}"))
    });
    format_quota(
        allowance
            .get("tier")
            .and_then(Value::as_str)
            .map(str::to_owned),
        windows,
        "unavailable",
    )
}

enum FetchError {
    Unauthorized,
    Failed,
}

enum QuotaEndpoint<'a> {
    Grok,
    Antigravity { url: &'a str, user_agent: &'a str },
}

/// Sends one HTTP JSON request over Rig's shared HTTP transport within a
/// single end-to-end `deadline`.
fn fetch_json(
    runtime: &tokio::runtime::Handle,
    http: &DynHttpClient,
    endpoint: QuotaEndpoint<'_>,
    bearer: &str,
    deadline: Instant,
) -> Result<Value, FetchError> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(FetchError::Failed);
    }
    let mut auth =
        HeaderValue::from_str(&format!("Bearer {bearer}")).map_err(|_| FetchError::Failed)?;
    auth.set_sensitive(true);
    let authorized = |builder: axum::http::request::Builder| {
        builder
            .header(header::AUTHORIZATION, auth)
            .header(header::ACCEPT, "application/json")
    };
    let (builder, payload) = match endpoint {
        QuotaEndpoint::Grok => (
            authorized(Request::get(
                "https://cli-chat-proxy.grok.com/v1/billing?format=credits",
            )),
            Bytes::new(),
        ),
        QuotaEndpoint::Antigravity { url, user_agent } => (
            authorized(Request::post(url))
                .header(header::USER_AGENT, user_agent)
                .header(header::CONTENT_TYPE, "application/json"),
            Bytes::from_static(b"{}"),
        ),
    };
    let request = builder
        .body(http_client::RequestBody::Bytes(payload))
        .map_err(|_| FetchError::Failed)?;
    runtime.block_on(async move {
        tokio::time::timeout(remaining, async move {
            let response = http.send(request).await.map_err(|_| FetchError::Failed)?;
            let status = response.status();
            if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
                return Err(FetchError::Unauthorized);
            }
            if !status.is_success() {
                return Err(FetchError::Failed);
            }
            let bytes = response
                .into_body()
                .read_all()
                .await
                .map_err(|_| FetchError::Failed)?;
            serde_json::from_slice(&bytes).map_err(|_| FetchError::Failed)
        })
        .await
        .map_err(|_| FetchError::Failed)?
    })
}

/// Queries Grok's billing endpoint using the CLI's cached sign-in token,
/// falling back to `grok usage --json` within a single [`PROBE_TIMEOUT`] budget.
fn probe_grok_usage(
    processes: &Processes,
    runtime: &tokio::runtime::Handle,
    http: Option<&DynHttpClient>,
    program: &Path,
) -> String {
    let deadline = Instant::now() + PROBE_TIMEOUT;
    if let Some(http) = http
        && let Some(token) =
            read_json(crate::bridge::grok::signed_in()).and_then(|v| grok_token(&v))
        && let Ok(value) = fetch_json(runtime, http, QuotaEndpoint::Grok, &token, deadline)
        && let Some(formatted) = parse_grok_billing(&value)
    {
        return formatted;
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    match probe_cli_json(processes, program, &["usage", "--json"], &[], remaining) {
        Ok(value) => parse_grok_usage(&value),
        Err(Some(text)) => format_grok_usage_error(&text),
        Err(None) => "not installed".to_owned(),
    }
}

/// Extracts the Grok Build bearer token from parsed `~/.grok/auth.json`.
pub(crate) fn grok_token(value: &Value) -> Option<String> {
    let key = |entry: &Value| {
        entry
            .get("key")
            .and_then(Value::as_str)
            .filter(|tok| !tok.is_empty())
            .map(str::to_owned)
    };
    if let Some(token) = key(value) {
        return Some(token);
    }
    let map = value.as_object()?;
    map.iter()
        .find_map(|(host, entry)| {
            let lower = host.to_ascii_lowercase();
            (lower.contains("x.ai") || lower.contains("grok"))
                .then(|| key(entry))
                .flatten()
        })
        .or_else(|| {
            (map.len() == 1)
                .then(|| map.values().find_map(key))
                .flatten()
        })
}

/// Formats Grok's `/v1/billing?format=credits` response.
pub(crate) fn parse_grok_billing(value: &Value) -> Option<String> {
    let config = value.get("config").unwrap_or(value);
    let pct = config
        .get("creditUsagePercent")
        .and_then(Value::as_f64)
        .or_else(|| {
            config
                .get("productUsage")
                .and_then(Value::as_array)?
                .iter()
                .find_map(|item| item.get("usagePercent").and_then(Value::as_f64))
        })?;
    let period = match config
        .pointer("/currentPeriod/type")
        .and_then(Value::as_str)
    {
        Some(kind) if kind.contains("WEEKLY") => "weekly",
        Some(kind) if kind.contains("MONTHLY") => "monthly",
        Some(kind) if kind.contains("DAILY") => "daily",
        _ => "period",
    };
    let reset = reset_iso(
        config
            .pointer("/currentPeriod/end")
            .or_else(|| config.get("billingPeriodEnd"))
            .and_then(Value::as_str),
    );
    Some(format!("{period} {pct:.0}% used{reset}"))
}

/// Queries Antigravity's quota endpoint using `agy`'s stored OAuth access token.
fn probe_antigravity_usage(
    runtime: &tokio::runtime::Handle,
    http: Option<&DynHttpClient>,
) -> String {
    let Some(http) = http else {
        return "unavailable (no HTTP client)".to_owned();
    };
    let Some((token, business)) =
        read_json(crate::bridge::antigravity::signed_in()).and_then(|v| antigravity_token(&v))
    else {
        return "unavailable (not signed in: run `agy`)".to_owned();
    };
    let mut hosts = [
        "https://daily-cloudcode-pa.googleapis.com",
        "https://cloudcode-pa.googleapis.com",
    ];
    if business {
        hosts.reverse();
    }
    let ua = format!(
        "antigravity/hub/2.24.0 (aidev_client; os_type={}; arch={}; cl=963137146)",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let deadline = Instant::now() + PROBE_TIMEOUT;
    for host in hosts {
        let url = format!("{host}/v1internal:fetchAvailableModels");
        let endpoint = QuotaEndpoint::Antigravity {
            url: &url,
            user_agent: &ua,
        };
        match fetch_json(runtime, http, endpoint, &token, deadline) {
            Ok(value) => {
                if let Some(formatted) = parse_antigravity_usage(&value) {
                    return formatted;
                }
            }
            Err(FetchError::Unauthorized) => break,
            Err(FetchError::Failed) => {}
        }
    }
    "unavailable (could not query Antigravity quota; run `agy` to refresh sign-in)".to_owned()
}

/// Extracts `(access_token, is_oauth_business)` from parsed Antigravity
/// `oauth_creds.json`.
pub(crate) fn antigravity_token(value: &Value) -> Option<(String, bool)> {
    let token = [
        value.pointer("/token/access_token"),
        value.get("access_token"),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .find(|tok| !tok.is_empty())?
    .to_owned();
    let business = value.get("auth_method").and_then(Value::as_str) == Some("oauth-business");
    Some((token, business))
}

/// Summarizes Antigravity's `fetchAvailableModels` per-model `quotaInfo` by
/// model family (tightest remaining fraction per family).
pub(crate) fn parse_antigravity_usage(value: &Value) -> Option<String> {
    let models = value.get("models")?.as_object()?;
    let windows = [("Gemini", "gemini-"), ("Claude", "claude-")]
        .into_iter()
        .filter_map(|(label, prefix)| {
            let (rem, reset) = models
                .iter()
                .filter(|(id, _)| id.starts_with(prefix))
                .filter_map(|(_, entry)| {
                    let quota = entry.get("quotaInfo")?;
                    let reset = quota.get("resetTime").and_then(Value::as_str);
                    // Proto3 JSON omits default `0.0`: `resetTime` without
                    // `remainingFraction` means 100% exhausted.
                    let rem = quota
                        .get("remainingFraction")
                        .and_then(Value::as_f64)
                        .or_else(|| reset.map(|_| 0.0))?;
                    Some((rem, reset))
                })
                .reduce(|(best, best_reset), (rem, reset)| {
                    if rem < best || (rem == best && best_reset.is_none() && reset.is_some()) {
                        (rem, reset)
                    } else {
                        (best, best_reset)
                    }
                })?;
            let used = ((1.0 - rem.clamp(0.0, 1.0)) * 100.0).round();
            Some(format!("{label} {used:.0}% used{}", reset_iso(reset)))
        });
    let report = format_quota(None, windows, "");
    (!report.is_empty()).then_some(report)
}

/// Queries GitHub Copilot's subscription quota via `gh api --hostname github.com /copilot_internal/user`.
fn probe_copilot_usage(processes: &Processes) -> String {
    match probe_cli_json(
        processes,
        Path::new("gh"),
        &["api", "--hostname", "github.com", "/copilot_internal/user"],
        &[("GH_PROMPT_DISABLED", "1"), ("GH_NO_UPDATE_NOTIFIER", "1")],
        PROBE_TIMEOUT,
    ) {
        Ok(value) => parse_copilot_usage(&value),
        Err(None) => {
            "unavailable (install `gh` and run `gh auth login` for Copilot quota)".to_owned()
        }
        Err(Some(_)) => "unavailable (sign in with `gh auth login` for Copilot quota)".to_owned(),
    }
}

/// Formats GitHub's `/copilot_internal/user` quota response.
pub(crate) fn parse_copilot_usage(value: &Value) -> String {
    let reset = value
        .get("quota_reset_date")
        .or_else(|| value.get("quota_reset_date_utc"))
        .and_then(Value::as_str)
        .map(|ts| format!(" (resets {})", ts.get(..10).unwrap_or(ts)))
        .unwrap_or_default();
    let premium = value
        .pointer("/quota_snapshots/premium_interactions")
        .and_then(|premium| {
            if premium.get("unlimited").and_then(Value::as_bool) == Some(true) {
                return Some("premium unlimited".to_owned());
            }
            let pct_rem = premium.get("percent_remaining")?.as_f64()?;
            let used = (100.0 - pct_rem.clamp(0.0, 100.0)).round();
            let count = match (
                premium.get("remaining").and_then(Value::as_i64),
                premium.get("entitlement").and_then(Value::as_i64),
            ) {
                (Some(rem), Some(total)) if total > 0 => format!(" [{}/{total} left]", rem.max(0)),
                _ => String::new(),
            };
            Some(format!("premium {used:.0}% used{count}{reset}"))
        });
    format_quota(plan_label(value, "copilot_plan"), premium, "unavailable")
}

pub(crate) fn format_grok_usage_error(text: &str) -> String {
    let low = text.to_lowercase();
    if low.contains("/usage") || low.contains("can't show") {
        "unavailable (run `/usage` inside grok)".to_owned()
    } else if ["background", "daemon", "service", "leader"]
        .iter()
        .any(|word| low.contains(word))
    {
        "unavailable (Grok background service not running)".to_owned()
    } else {
        "unavailable (not signed in or unsupported CLI version)".to_owned()
    }
}

/// Formats `grok usage --json` output.
pub(crate) fn parse_grok_usage(value: &Value) -> String {
    if let Some(pct) = value
        .pointer("/usedPercent")
        .or_else(|| value.pointer("/used_percent"))
        .and_then(Value::as_f64)
    {
        return format!("{pct:.0}% used");
    }
    let windows = value
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(key, val)| {
            let pct = val
                .get("usedPercent")
                .or_else(|| val.get("used_percent"))
                .or_else(|| val.get("utilization"))
                .and_then(Value::as_f64)?;
            Some(format!("{key} {pct:.0}% used"))
        });
    format_quota(None, windows, "available (run `grok usage` for details)")
}

fn short_iso(ts: &str) -> &str {
    ts.get(..16).unwrap_or(ts)
}

fn format_relative_secs(target_epoch_secs: u64) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default();
    let delta = target_epoch_secs.saturating_sub(now);
    let (days, hours, mins) = (delta / 86_400, (delta % 86_400) / 3600, (delta % 3600) / 60);
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {mins}m")
    } else {
        format!("{mins}m")
    }
}
