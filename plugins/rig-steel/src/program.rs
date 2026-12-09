//! The thread side of a `run_steel` call: the sandboxed Steel engine, the
//! host functions it calls, and the conversion of Scheme values. Each host
//! function blocks this thread, never the app's loop or a task pool, on one
//! [`Harness`] call.

use std::io::{self, Write};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use futures::channel::oneshot;
use futures::future::Shared;
use rig_ecs::agent::{AgentId, TurnOutcome};
use rig_ecs::harness::CODE_MODE_TOOLS;
use rig_ecs::prelude::{Author, RequestId, StopCause};
use rig_ecs::spawn::AgentSpec;
use serde_json::{Map, Value};
use steel::SteelVal;
use steel::parser::lexer::TokenStream;
use steel::parser::tokens::TokenType;
use steel::rerrs::{ErrorKind, SteelErr};
use steel::steel_vm::builtin::BuiltInModule;
use steel::steel_vm::engine::Engine;

use crate::{Control, Harness, HarnessError, Limits, RUN_STEEL, capped, wait};

/// Steel's modules that reach the host. Steel's sandboxed engine still
/// registers some of them for `require-builtin`; each is replaced by an
/// empty module.
const HOST_MODULES: [&str; 7] = [
    "steel/process",
    "steel/git",
    "steel/tcp",
    "steel/http",
    "steel/polling",
    "steel/ffi",
    "steel/threads",
];

/// Names a program may not use: module loading, evaluation of built code
/// (through which a program could reach anything above), procedural macros
/// (which can build such names), the environment, native threads, and
/// sleeps and standard streams that no interrupt reaches.
const DENIED: [&str; 22] = [
    "require",
    "require-builtin",
    "provide",
    "load",
    "load-expanded",
    "eval",
    "eval!",
    "eval-string",
    "expand!",
    "run!",
    "env-var",
    "defmacro",
    "datum->syntax",
    "syntax-case",
    "spawn-native-thread",
    "time/sleep-ms",
    "block-on",
    "local-executor/block-on",
    "async-exec",
    "stdin",
    "stdout",
    "load-from-module!",
];

/// Prefixes of the engine's private names, which reach its modules and
/// default ports directly.
const DENIED_PREFIXES: [&str; 3] = ["#", "%", "Engine::"];

/// The global the program's captured output port is bound to; its `#`
/// prefix keeps it out of the program's reach.
const OUTPUT_PORT: &str = "#%rig-steel-output";

/// Why an agent function is refused without Subagents.
const NO_SUBAGENTS: &str = "agents come with the Subagents plugin, which is off; the user turns \
     it on with `rig plugin enable rig_basics::subagents::SubagentsPlugin`, and it applies after \
     a restart";

/// Why a host function stops when its call is cancelled.
const CANCELLED: &str = "the run_steel call was cancelled";

/// How a program ended.
pub(crate) struct Ended {
    /// What it printed, capped.
    pub printed: String,
    /// The text of its final value, or why it failed.
    pub outcome: Result<String, String>,
}

/// Runs `code` to its end on the calling thread.
pub(crate) fn run(code: String, host: Host) -> Ended {
    let printed = Printed::new(host.limits.max_output_bytes);
    let outcome = run_program(code, host, printed.clone());
    Ended {
        printed: printed.text(),
        outcome,
    }
}

fn run_program(code: String, host: Host, printed: Printed) -> Result<String, String> {
    refuse_denied(&code)?;
    let mut engine = Engine::new_sandboxed();
    for module in HOST_MODULES {
        engine.register_module(BuiltInModule::new(module));
    }
    let host = Arc::new(host);
    if !host.control.attach(engine.get_thread_state_controller()) {
        return Err(CANCELLED.to_owned());
    }
    engine.register_value(OUTPUT_PORT, SteelVal::new_dyn_writer_port(printed));
    engine
        .run(format!(
            "(current-output-port {OUTPUT_PORT}) (current-error-port {OUTPUT_PORT}) \
             (current-input-port (open-input-string \"\"))"
        ))
        .map_err(|error| format!("the sandbox did not start: {error}"))?;
    register_host_functions(&mut engine, &host);
    host.control.resume_clock();
    let ran = engine.run(code);
    host.control.pause_clock();
    match ran {
        Ok(values) => Ok(capped(
            text_of_value(values.last()),
            host.limits.max_output_bytes,
        )),
        Err(error) => Err(engine
            .raise_error_to_string(error.clone())
            .unwrap_or_else(|| error.to_string())),
    }
}

/// Refuses a program that names something outside the sandbox.
fn refuse_denied(code: &str) -> Result<(), String> {
    for token in TokenStream::new(code, true, None).flatten() {
        let name = match token.ty {
            TokenType::Require => "require",
            TokenType::Identifier(_) => token.source,
            _ => continue,
        };
        let denied = DENIED.contains(&name)
            || DENIED_PREFIXES
                .iter()
                .any(|prefix| name.starts_with(prefix));
        if denied {
            return Err(format!(
                "`{name}` is not available: a {RUN_STEEL} program reaches the host only \
                 through its host functions. Nothing ran."
            ));
        }
    }
    Ok(())
}

/// The text a program's final value stands for: a string as it is,
/// nothing as empty, anything else as JSON, or as Scheme writes it.
fn text_of_value(value: Option<&SteelVal>) -> String {
    match value {
        None | Some(SteelVal::Void) => String::new(),
        Some(SteelVal::StringV(text)) => text.to_string(),
        Some(value) => to_json(value)
            .ok()
            .and_then(|json| serde_json::to_string_pretty(&json).ok())
            .unwrap_or_else(|| value.to_string()),
    }
}

/// A Scheme value as JSON: hash maps with string or symbol keys become
/// objects, lists and vectors arrays, symbols and characters strings.
fn to_json(value: &SteelVal) -> Result<Value, String> {
    Ok(match value {
        SteelVal::Void => Value::Null,
        SteelVal::BoolV(value) => Value::Bool(*value),
        SteelVal::IntV(value) => Value::from(*value),
        SteelVal::NumV(value) => serde_json::Number::from_f64(*value)
            .map(Value::Number)
            .ok_or_else(|| format!("{value} has no JSON form"))?,
        SteelVal::StringV(text) | SteelVal::SymbolV(text) => Value::String(text.to_string()),
        SteelVal::CharV(value) => Value::String(value.to_string()),
        SteelVal::ListV(items) => {
            Value::Array(items.iter().map(to_json).collect::<Result<_, _>>()?)
        }
        SteelVal::VectorV(items) => {
            Value::Array(items.iter().map(to_json).collect::<Result<_, _>>()?)
        }
        SteelVal::HashMapV(map) => {
            let mut object = Map::new();
            for (key, item) in map.iter() {
                let key = match key {
                    SteelVal::StringV(key) | SteelVal::SymbolV(key) => key.to_string(),
                    other => return Err(format!("the key {other} is not a string or symbol")),
                };
                object.insert(key, to_json(item)?);
            }
            Value::Object(object)
        }
        other => return Err(format!("{other} has no JSON form")),
    })
}

/// A string argument.
fn string(value: &SteelVal, what: &str) -> Result<String, String> {
    match value {
        SteelVal::StringV(text) => Ok(text.to_string()),
        other => Err(format!("{what} must be a string, not {other}")),
    }
}

/// An optional hash map argument, as a JSON object.
fn options(value: Option<&SteelVal>, what: &str) -> Result<Map<String, Value>, String> {
    match value.map(to_json).transpose()? {
        None => Ok(Map::new()),
        Some(Value::Object(map)) => Ok(map),
        Some(_) => Err(format!("{what} must be a hash map")),
    }
}

/// Binds the host functions in `engine`, each to one [`Host`] method; the
/// agent functions refuse every call when the host has no agents.
fn register_host_functions(engine: &mut Engine, host: &Arc<Host>) {
    let functions: [(&'static str, bool, HostFunction); 4] = [
        ("spawn-agent", true, |host, args| match args {
            [name] => host.spawn_agent(name, None),
            [name, options] => host.spawn_agent(name, Some(options)),
            _ => Err("expects a name and optionally an options hash".to_owned()),
        }),
        ("send", true, |host, args| match args {
            [agent, text] => host.send(agent, text),
            _ => Err("expects an agent id and a text".to_owned()),
        }),
        ("reply", true, |host, args| match args {
            [request] => host.reply(request),
            _ => Err("expects a request id".to_owned()),
        }),
        ("call-tool", false, |host, args| match args {
            [name] => host.call_tool(name, None),
            [name, args] => host.call_tool(name, Some(args)),
            _ => Err("expects a tool name and optionally an args hash".to_owned()),
        }),
    ];
    for (name, agent, function) in functions {
        let host = host.clone();
        let bound = move |args: &[SteelVal]| {
            let allowed = if agent && !host.agents {
                Err(NO_SUBAGENTS.to_owned())
            } else {
                host.count_call()
            };
            allowed
                .and_then(|()| function(&host, args))
                .map_err(|why| SteelErr::new(ErrorKind::Generic, format!("{name}: {why}")))
        };
        engine.register_value(name, SteelVal::anonymous_boxed_function(Arc::new(bound)));
    }
}

/// A host function: checks its Scheme arguments and makes one [`Harness`]
/// call.
type HostFunction = fn(&Host, &[SteelVal]) -> Result<SteelVal, String>;

/// One `run_steel` call's way to the host: the [`Harness`] calls its
/// program makes, as the calling agent.
pub(crate) struct Host {
    harness: Harness,
    /// The calling agent.
    me: AgentId,
    /// Whether the agent functions work: Subagents is on.
    agents: bool,
    /// The `run_steel` call's id, which prefixes the ids of its requests.
    call: String,
    /// The execution clock and the interrupt switch.
    control: Arc<Control>,
    /// Resolves when the call is cancelled.
    cancelled: Shared<oneshot::Receiver<()>>,
    /// How many host functions the program called.
    calls: AtomicU32,
    /// The bounds it runs within.
    limits: Limits,
    /// How many requests it sent, which numbers their ids.
    sent: AtomicU32,
    /// The agents it spawned, which `send` reaches.
    spawned: Mutex<Vec<AgentId>>,
}

impl Host {
    pub(crate) fn new(
        harness: Harness,
        (me, call, agents): (AgentId, String, bool),
        control: Arc<Control>,
        cancelled: Shared<oneshot::Receiver<()>>,
        limits: Limits,
    ) -> Self {
        Self {
            harness,
            me,
            agents,
            call,
            control,
            cancelled,
            calls: AtomicU32::new(0),
            limits,
            sent: AtomicU32::new(0),
            spawned: Mutex::new(Vec::new()),
        }
    }

    fn count_call(&self) -> Result<(), String> {
        let made = self.calls.fetch_add(1, Ordering::Relaxed);
        self.limits.call(made)
    }

    /// Waits for a [`Harness`] call on this thread; its error as text for
    /// the program.
    fn wait<T>(&self, work: impl Future<Output = Result<T, HarnessError>>) -> Result<T, String> {
        wait(&self.control, &self.cancelled, work)
            .ok_or_else(|| CANCELLED.to_owned())?
            .map_err(|error| error.to_string())
    }

    fn spawn_agent(
        &self,
        name: &SteelVal,
        settings: Option<&SteelVal>,
    ) -> Result<SteelVal, String> {
        let mut spec = AgentSpec {
            name: string(name, "the name")?,
            ..AgentSpec::default()
        };
        for (key, value) in options(settings, "the options")? {
            match (key.as_str(), value) {
                ("model", Value::String(model)) => spec.model = Some(model),
                ("system-prompt", Value::String(prompt)) => spec.system_prompt = Some(prompt),
                ("tools", Value::Array(tools)) => {
                    let tools = tools
                        .into_iter()
                        .map(|tool| match tool {
                            Value::String(tool) => Ok(tool),
                            other => Err(format!("a tool name must be a string, not {other}")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    spec.tools = Some(tools);
                }
                ("model" | "system-prompt", _) => return Err(format!("'{key} must be a string")),
                ("tools", _) => return Err("'tools must be a list of tool names".to_owned()),
                _ => {
                    return Err(format!(
                        "unknown option '{key}; the options are 'model, 'system-prompt and 'tools"
                    ));
                }
            }
        }
        let id = self.wait(self.harness.spawn_agent(spec, Some(self.me.clone())))?;
        if let Ok(mut spawned) = self.spawned.lock() {
            spawned.push(id.clone());
        }
        Ok(SteelVal::StringV(id.0.into()))
    }

    fn send(&self, agent: &SteelVal, text: &SteelVal) -> Result<SteelVal, String> {
        let to = AgentId(string(agent, "the agent id")?);
        let text = string(text, "the text")?;
        let mine = self
            .spawned
            .lock()
            .is_ok_and(|spawned| spawned.contains(&to));
        if !mine {
            return Err(format!(
                "`{}` is not an agent this program spawned; send reaches only those",
                to.0
            ));
        }
        let number = self.sent.fetch_add(1, Ordering::Relaxed);
        let request = RequestId(format!("{}.{number}", self.call));
        let author = Author::agent(self.me.clone(), Some(request));
        let request = self.wait(self.harness.send(to, text, author))?;
        Ok(SteelVal::StringV(request.0.into()))
    }

    fn reply(&self, request: &SteelVal) -> Result<SteelVal, String> {
        let request = RequestId(string(request, "the request id")?);
        match self.wait(self.harness.reply(request))? {
            TurnOutcome::Answered(message) => Ok(SteelVal::StringV(
                message.final_answer().unwrap_or_default().into(),
            )),
            TurnOutcome::Failed(why) => Err(format!("the agent's turn failed: {why}")),
            TurnOutcome::Stopped(stop) => match stop.cause() {
                StopCause::User => Err("the agent was stopped before it answered".to_owned()),
                cause => Err(format!("the agent was stopped before it answered: {cause}")),
            },
        }
    }

    fn call_tool(&self, name: &SteelVal, args: Option<&SteelVal>) -> Result<SteelVal, String> {
        let name = string(name, "the tool name")?;
        if CODE_MODE_TOOLS.contains(&name.as_str()) {
            return Err(format!("a program cannot call {name}"));
        }
        let args = options(args, "the args")?;
        let result = self.wait(self.harness.call_tool(
            self.me.clone(),
            &name,
            Value::Object(args),
        ))?;
        let text = result
            .output()
            .as_content()
            .iter()
            .map(|item| item.to_text("[image]"))
            .collect::<Vec<_>>()
            .join("\n");
        if !result.is_success() {
            Err(text)
        } else {
            Ok(SteelVal::StringV(text.into()))
        }
    }
}

/// The program's output port: keeps the first [`Limits::max_output_bytes`]
/// bytes written to it and drops the rest.
#[derive(Clone)]
struct Printed(Arc<Mutex<PrintedBytes>>);

struct PrintedBytes {
    bytes: Vec<u8>,
    most: usize,
    cut: bool,
}

impl Printed {
    fn new(most: usize) -> Self {
        let bytes = PrintedBytes {
            bytes: Vec::new(),
            most,
            cut: false,
        };
        Self(Arc::new(Mutex::new(bytes)))
    }

    fn text(&self) -> String {
        let Ok(printed) = self.0.lock() else {
            return String::new();
        };
        let mut bytes = printed.bytes.as_slice();
        // The cap can split the last character: drop only that incomplete tail.
        if printed.cut
            && let Some(lead) = bytes.iter().rposition(|byte| byte & 0xC0 != 0x80)
            && let Some((whole, tail)) = bytes.split_at_checked(lead)
            && std::str::from_utf8(tail).is_err_and(|error| error.error_len().is_none())
        {
            bytes = whole;
        }
        let mut text = String::from_utf8_lossy(bytes).into_owned();
        if printed.cut {
            text.push_str(&format!(
                "\n[printed output cut at {} bytes (`[steel] max_output_bytes`)]",
                printed.most
            ));
        }
        text
    }
}

impl Write for Printed {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Ok(mut printed) = self.0.lock() {
            let room = printed.most.saturating_sub(printed.bytes.len());
            printed.bytes.extend(buf.iter().take(room));
            if buf.len() > room {
                printed.cut = true;
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
