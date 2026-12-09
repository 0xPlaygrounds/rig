use std::time::{Duration, Instant};

use futures::future::{Either, select};
use futures_timer::Delay;
use rig_core::tool::ToolResult;
use rig_ecs::agent::AgentId;
use rig_ecs::harness::Harness;
use wasmi::{
    Caller, Config, Engine, Error, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder,
    TypedResumableCall,
};

use crate::{CODE_MODE_TOOLS, Control, Limits, RunError, failure};

const FUEL_SLICE: u64 = 250_000;
const MAX_OUTPUT: usize = 64 * 1024;
const MAX_REQUEST: usize = 64 * 1024;
const MAX_RESPONSE: usize = 64 * 1024;

struct Host {
    limits: StoreLimits,
    harness: Harness,
    agent: AgentId,
    control: Control,
    deadline: Instant,
    calls_left: u32,
    pending: Option<String>,
    output_left: usize,
    printed: String,
}

pub(crate) fn execute(
    wasm: &[u8],
    harness: Harness,
    agent: AgentId,
    limits: Limits,
    control: Control,
) -> ToolResult {
    let engine = engine();
    let mut store = Store::new(
        &engine,
        Host {
            limits: StoreLimitsBuilder::new()
                .memory_size(usize::from(limits.max_memory_mb.get()).saturating_mul(1024 * 1024))
                .table_elements(10_000)
                .instances(1)
                .memories(1)
                .tables(1)
                .trap_on_grow_failure(true)
                .build(),
            harness,
            agent,
            control,
            deadline: Instant::now() + Duration::from_secs(limits.max_seconds.get().into()),
            calls_left: limits.max_calls.get(),
            pending: None,
            output_left: MAX_OUTPUT,
            printed: String::new(),
        },
    );
    store.limiter(|host| &mut host.limits);
    let outcome = run(wasm, &engine, &mut store, limits.max_fuel.get());
    let printed = std::mem::take(&mut store.data_mut().printed);
    match outcome {
        Ok(()) => ToolResult::success(printed.into()),
        Err(error) if printed.is_empty() => failure(error),
        Err(error) => failure(format!("{error}\nPrinted before failure:\n{printed}")),
    }
}

fn engine() -> Engine {
    let mut config = Config::default();
    config
        .allow_start_fn(false)
        .consume_fuel(true)
        .set_max_recursion_depth(256)
        .set_max_stack_height(512 * 1024);
    Engine::new(&config)
}

fn run(
    wasm: &[u8],
    engine: &Engine,
    store: &mut Store<Host>,
    mut remaining: u64,
) -> Result<(), Error> {
    store.data().check()?;
    let module = Module::new(engine, wasm)?;
    for export in module.exports() {
        if !matches!(export.name(), "rig_main" | "memory") {
            return Err(Error::new(format!(
                "Unexpected WebAssembly export: {}",
                export.name()
            )));
        }
    }
    let mut linker = Linker::new(engine);
    linker.func_wrap("rig", "call", call)?;
    linker.func_wrap("rig", "take", take)?;
    linker.func_wrap("rig", "print", print)?;
    let instance = linker.instantiate_and_start(&mut *store, &module)?;
    if instance.get_memory(&*store, "memory").is_none() {
        return Err(Error::new("Guest memory export is missing"));
    }
    let entry = instance.get_typed_func::<(), ()>(&*store, "rig_main")?;
    store.data().check()?;
    let mut fuel = FUEL_SLICE.min(remaining);
    store.set_fuel(fuel)?;
    let mut state = entry.call_resumable(&mut *store, ())?;
    loop {
        store.data().check()?;
        match state {
            TypedResumableCall::Finished(()) => return Ok(()),
            TypedResumableCall::HostTrap(trap) => {
                return Err(Error::new(trap.host_error().to_string()));
            }
            TypedResumableCall::OutOfFuel(paused) => {
                remaining -= fuel - store.get_fuel()?;
                let required = paused.required_fuel();
                if required > remaining || remaining == 0 {
                    return Err(trap(RunError::Fuel));
                }
                // A bulk instruction may need more than one slice. Its memory work
                // is bounded by the store's memory and table limits.
                fuel = FUEL_SLICE.max(required).min(remaining);
                store.set_fuel(fuel)?;
                state = paused.resume(&mut *store)?;
            }
        }
    }
}

impl Host {
    fn check(&self) -> Result<(), Error> {
        self.control.check().map_err(trap)?;
        if Instant::now() >= self.deadline {
            return Err(trap(RunError::RuntimeTimeout));
        }
        Ok(())
    }

    fn stage(&mut self, ok: bool, text: &str) -> Result<i32, Error> {
        let (ok, text) = if text.len() > MAX_RESPONSE {
            (false, "Tool response exceeds 64 KiB")
        } else {
            (ok, text)
        };
        let len =
            i32::try_from(text.len()).map_err(|_| Error::new("Tool response length overflow"))?;
        self.pending = Some(text.to_owned());
        Ok(if ok { len } else { !len })
    }
}

fn trap(error: RunError) -> Error {
    Error::new(error.to_string())
}

fn memory(caller: &Caller<'_, Host>) -> Result<Memory, Error> {
    caller
        .get_export("memory")
        .and_then(|item| item.into_memory())
        .ok_or_else(|| Error::new("Guest memory export is missing"))
}

fn read<'a>(caller: &'a Caller<'_, Host>, ptr: u32, len: u32) -> Result<&'a str, Error> {
    std::str::from_utf8(read_bytes(caller, ptr, len)?)
        .map_err(|_| Error::new("Guest string is not UTF-8"))
}

fn read_bytes<'a>(caller: &'a Caller<'_, Host>, ptr: u32, len: u32) -> Result<&'a [u8], Error> {
    let start = ptr as usize;
    let end = start
        .checked_add(len as usize)
        .ok_or_else(|| Error::new("Guest pointer overflow"))?;
    memory(caller)?
        .data(caller)
        .get(start..end)
        .ok_or_else(|| Error::new("Guest pointer out of bounds"))
}

fn call(
    mut caller: Caller<'_, Host>,
    a: u32,
    a_len: u32,
    b: u32,
    b_len: u32,
) -> Result<i32, Error> {
    caller.data().check()?;
    let host = caller.data_mut();
    if host.pending.is_some() {
        return Err(Error::new("Invalid guest call sequence"));
    }
    host.calls_left = host
        .calls_left
        .checked_sub(1)
        .ok_or_else(|| Error::new("Rust code mode reached its tool call limit"))?;
    if (a_len as u64) + (b_len as u64) > MAX_REQUEST as u64 {
        return host.stage(false, "Tool request exceeds 64 KiB");
    }
    let name = read(&caller, a, a_len)?.to_owned();
    let json = read(&caller, b, b_len)?.to_owned();
    let host = caller.data_mut();
    if CODE_MODE_TOOLS.contains(&name.as_str()) {
        return host.stage(false, "Recursive code-mode calls are not allowed");
    }
    let args = match serde_json::from_str::<serde_json::Value>(&json) {
        Ok(args) if args.is_object() => args,
        Ok(_) => return host.stage(false, "Tool arguments must be a JSON object"),
        Err(error) => return host.stage(false, &format!("Invalid tool arguments: {error}")),
    };
    let result = {
        let wait = host.harness.call_tool(host.agent.clone(), &name, args);
        let timeout = Delay::new(host.deadline.saturating_duration_since(Instant::now()));
        match futures::executor::block_on(select(
            std::pin::pin!(wait),
            select(host.control.cancelled.clone(), timeout),
        )) {
            Either::Left((result, _)) => result,
            Either::Right((Either::Left(_), _)) => return Err(trap(RunError::Cancelled)),
            Either::Right((Either::Right(_), _)) => return Err(trap(RunError::RuntimeTimeout)),
        }
    };
    host.check()?;
    match result {
        Ok(result) => match result.output().as_text() {
            Some(text) => host.stage(result.is_success(), text),
            None => host.stage(false, "Tool did not return text"),
        },
        Err(error) => host.stage(false, &error.to_string()),
    }
}

fn take(mut caller: Caller<'_, Host>, dst: u32, len: u32) -> Result<i32, Error> {
    caller.data().check()?;
    let text = caller
        .data_mut()
        .pending
        .take()
        .ok_or_else(|| Error::new("No pending tool response"))?;
    if len as usize != text.len() {
        return Err(Error::new("Guest response buffer has the wrong length"));
    }
    memory(&caller)?.write(&mut caller, dst as usize, text.as_bytes())?;
    Ok(len as i32)
}

fn print(mut caller: Caller<'_, Host>, ptr: u32, len: u32) -> Result<(), Error> {
    caller.data().check()?;
    let left = caller.data().output_left;
    let text = print_prefix(left, len, |len| read_bytes(&caller, ptr, len))?.to_owned();
    let host = caller.data_mut();
    // A split scalar consumes the rest of the byte budget, even if not appended.
    host.output_left = left.saturating_sub(len as usize);
    host.printed.push_str(&text);
    Ok(())
}

fn print_prefix<'a>(
    left: usize,
    len: u32,
    read: impl FnOnce(u32) -> Result<&'a [u8], Error>,
) -> Result<&'a str, Error> {
    if left == 0 {
        return Ok("");
    }
    let prefix = read(len.min(left as u32))?;
    match std::str::from_utf8(prefix) {
        Ok(text) => Ok(text),
        Err(err) if len as usize > left && err.error_len().is_none() => {
            let valid = prefix
                .get(..err.valid_up_to())
                .ok_or_else(|| Error::new("Invalid print boundary"))?;
            std::str::from_utf8(valid).map_err(|_| Error::new("Guest string is not UTF-8"))
        }
        Err(_) => Err(Error::new("Guest string is not UTF-8")),
    }
}

#[cfg(test)]
mod tests;
