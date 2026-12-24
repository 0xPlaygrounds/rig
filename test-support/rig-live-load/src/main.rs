//! `cargo run --release -p rig-live-load`: see the README.

mod call;
mod serve;

use std::process::{ExitCode, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rig_live_fakes::Protocol;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

use crate::call::{Heard, Subject};

const USAGE: &str = "\
usage: cargo run --release -p rig-live-load -- [options]

Starts live voice calls at a fixed rate against fakes in a process of their own, and
tells what a person on each would have heard. No provider is called.

  --provider NAME   gpt-live, realtime or gemini (default gpt-live)
  --subject NAME    rig, or bare: a socket with no Rig, which has to do better than Rig
                    for its numbers to be Rig's own (default both, bare first)
  --calls LIST      calls at once, comma separated (default 25,50,100,200,400)
  --seconds N       how long each call lasts (default 20)
  --threads N       the threads the calls run on (default 2)";

struct Options {
    provider: Protocol,
    subjects: Vec<Subject>,
    calls: Vec<usize>,
    seconds: u32,
    threads: usize,
}

fn provider(name: &str) -> Result<Protocol> {
    Ok(match name {
        "gpt-live" => Protocol::GptLive,
        "realtime" => Protocol::OpenAiRealtime,
        "gemini" => Protocol::GeminiLive,
        _ => bail!("no provider {name}\n{USAGE}"),
    })
}

const fn name(provider: Protocol) -> &'static str {
    match provider {
        Protocol::OpenAiRealtime => "realtime",
        Protocol::GeminiLive => "gemini",
        _ => "gpt-live",
    }
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let mut options = Options {
        provider: Protocol::GptLive,
        subjects: vec![Subject::Bare, Subject::Rig],
        calls: vec![25, 50, 100, 200, 400],
        seconds: 20,
        threads: 2,
    };
    while let Some(arg) = args.next() {
        let value = args
            .next()
            .with_context(|| format!("{arg} takes a value\n{USAGE}"))?;
        match arg.as_str() {
            "--provider" => options.provider = provider(&value)?,
            "--subject" => {
                options.subjects = vec![match value.as_str() {
                    "rig" => Subject::Rig,
                    "bare" => Subject::Bare,
                    _ => bail!("no subject {value}\n{USAGE}"),
                }];
            }
            "--calls" => {
                options.calls = value.split(',').map(str::parse).collect::<Result<_, _>>()?
            }
            "--seconds" => options.seconds = value.parse()?,
            "--threads" => options.threads = value.parse()?,
            _ => bail!("no option {arg}\n{USAGE}"),
        }
    }
    if options.seconds < 2 || options.threads == 0 || options.calls.contains(&0) {
        bail!("a level takes calls, threads and two seconds at least");
    }
    Ok(options)
}

/// What this process has used: seconds of processor time, and bytes of memory now.
fn used() -> Result<(f64, u64)> {
    let stat = std::fs::read_to_string("/proc/self/stat").context("this reads Linux's /proc")?;
    let fields: Vec<&str> = stat
        .rsplit(')')
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .collect();
    let ticks = |at: usize| fields.get(at).and_then(|field| field.parse::<f64>().ok());
    let time = ticks(11).zip(ticks(12)).context("no processor time")?;
    let memory = std::fs::read_to_string("/proc/self/statm")?;
    let pages = memory
        .split_whitespace()
        .nth(1)
        .and_then(|pages| pages.parse::<u64>().ok());
    // The kernel reports time in hundredths of a second, whatever its own tick.
    Ok((
        (time.0 + time.1) / 100.0,
        pages.context("no memory")? * page()?,
    ))
}

fn page() -> Result<u64> {
    let maps = std::fs::read_to_string("/proc/self/smaps")?;
    let size = maps
        .lines()
        .find_map(|line| line.strip_prefix("KernelPageSize:"));
    let size = size.and_then(|size| size.trim().strip_suffix(" kB"));
    Ok(size.context("no page size")?.trim().parse::<u64>()? * 1024)
}

/// The value below which `part` of the sorted `values` lie.
fn quantile(values: &[Duration], part: f64) -> Duration {
    let at = (values.len() as f64 * part) as usize;
    values
        .get(at.min(values.len().saturating_sub(1)))
        .copied()
        .unwrap_or_default()
}

/// Runs `calls` at once: they arrive at a fixed rate for one call's length, and a
/// level lasts three, so that the middle one holds them all.
async fn level(options: &Options, subject: Subject, calls: usize) -> Result<()> {
    let length = Duration::from_secs(u64::from(options.seconds));
    let arrivals = calls * 2;
    let mut server = Command::new(std::env::current_exe()?)
        .args(["serve", name(options.provider)])
        .args([arrivals.to_string(), options.seconds.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let out = server.stdout.take().context("no output of the fakes")?;
    let mut lines = BufReader::new(out).lines();
    let mut urls = Vec::with_capacity(arrivals);
    while urls.len() < arrivals {
        urls.push(lines.next_line().await?.context("the fakes ended")?);
    }
    let (start, before) = (Instant::now(), used()?);
    let every = length / u32::try_from(calls)?;
    let mut running = Vec::with_capacity(arrivals);
    let mut peak = before.1;
    for (at, url) in (0..).zip(urls) {
        // By the clock and not by the last start: a late one does not delay the rest.
        tokio::time::sleep_until((start + every * at).into()).await;
        running.push(tokio::spawn(call::run(
            subject,
            options.provider,
            url,
            length,
        )));
        peak = peak.max(used()?.1);
    }
    let (mut failed, mut heard) = (Vec::new(), Heard::default());
    for call in running {
        match call.await? {
            Ok(call) => heard.add(call),
            Err(error) => failed.push(format!("{error:#}")),
        }
    }
    let after = used()?;
    heard.gaps.sort_unstable();
    heard.late.sort_unstable();
    let broken = heard
        .calls
        .iter()
        .filter(|gap| **gap > call::AUDIBLE)
        .count();
    let ms = |at: Duration| at.as_secs_f64() * 1_000.0;
    let seconds = length.as_secs_f64() * arrivals as f64;
    println!(
        "{:<5} {calls:>5} {:>6.2} {:>9.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>7} {:>6}",
        subject.name(),
        (after.0 - before.0) / seconds * 100.0,
        (peak.saturating_sub(before.1)) as f64 / calls as f64 / 1024.0,
        ms(quantile(&heard.gaps, 0.99)),
        ms(heard.gaps.last().copied().unwrap_or_default()),
        ms(quantile(&heard.late, 0.99)),
        ms(heard.late.last().copied().unwrap_or_default()),
        format!("{broken}/{arrivals}"),
        failed.len(),
    );
    if let Some(error) = failed.first() {
        println!("      the first that failed: {error}");
    }
    Ok(())
}

async fn run(options: &Options) -> Result<()> {
    println!(
        "{}, {} s a call, {} threads. A gap is heard from {} ms.",
        name(options.provider),
        options.seconds,
        options.threads,
        call::AUDIBLE.as_millis()
    );
    println!(
        "{:<5} {:>5} {:>6} {:>9} {:>8} {:>8} {:>8} {:>8} {:>7} {:>6}",
        "",
        "calls",
        "cpu %",
        "KiB/call",
        "gap p99",
        "gap max",
        "mic p99",
        "mic max",
        "broken",
        "failed"
    );
    for calls in &options.calls {
        for subject in &options.subjects {
            // A process of its own, so that none is given the memory of the last.
            let mut one = Command::new(std::env::current_exe()?);
            one.args(["level", "--provider", name(options.provider)])
                .args(["--subject", subject.name(), "--calls", &calls.to_string()])
                .args(["--seconds", &options.seconds.to_string()])
                .args(["--threads", &options.threads.to_string()])
                .kill_on_drop(true);
            let ended = one.status().await?;
            anyhow::ensure!(
                ended.success(),
                "{} with {calls} calls: {ended}",
                subject.name()
            );
        }
    }
    Ok(())
}

/// The one level [`run`] asked this process for.
async fn one(options: &Options) -> Result<()> {
    let level = options.subjects.first().zip(options.calls.first());
    let (subject, calls) = level.context("a level has a subject and calls")?;
    self::level(options, *subject, *calls).await
}

/// Runs `work` with the options of `args`, on as many threads as they say.
fn with(
    args: impl Iterator<Item = String>,
    work: impl AsyncFnOnce(Options) -> Result<()>,
) -> Result<()> {
    let options = options(args)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(options.threads)
        .enable_all()
        .build()?;
    runtime.block_on(work(options))
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1).peekable();
    let done = match args.peek().map(String::as_str) {
        Some("--help") => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Some("serve") => serve::run(args.skip(1).collect()),
        Some("level") => with(args.skip(1), async |options| one(&options).await),
        _ => with(args, async |options| run(&options).await),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}
