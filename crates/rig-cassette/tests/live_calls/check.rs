//! The check that makes real calls, and the two commands that read calls. See the README.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use super::call::{Call, longest};
use super::compare::{ALWAYS, Drift, Shown, drift, varied};
use super::known::known;
use super::plants::PLANTS;
use super::providers::{MODELS, Model};
use super::{show, versions};
use anyhow::{Context, Result, bail};
use futures::future::join_all;
use rig_live_fakes::calls::Scene;
use tokio::sync::Semaphore;

/// Where the options are. Without it, nothing is called.
const OPTIONS: &str = "RIG_LIVE_CHECK";

const USAGE: &str = "\
RIG_LIVE_CHECK holds the options, separated by spaces:

       --scene NAME ...
       show FILE...
       compare DIR DIR

Plays short calls with the fakes of rig-live-fakes and with the real providers,
and fails where they differ. It needs OPENAI_API_KEY and GEMINI_API_KEY, and
costs money.

  --cap USD       stop before the calls could cost more than this (default 10)
  --runs N        valid calls of each scene with each model (default 5, least 3)
  --model NAME    check only this model; may be repeated
  --scene NAME    check only this scene; may be repeated
  --out DIR       where the calls and the report go (default target/live-calls/TIME)
  --replay DIR    read the calls an earlier run left in DIR, and make none

A run that leaves out a model or a scene says PARTIAL, and never PASS.

show prints calls as people read them. compare tells whether the calls a second
version of Rig left in its DIR went better or worse than those of the first, or
whether that may be luck. Neither makes a call.";

struct Options {
    cap: f64,
    runs: usize,
    models: Vec<Model>,
    scenes: Vec<Scene>,
    out: PathBuf,
    replay: bool,
}

fn options(args: Vec<String>) -> Result<Options> {
    let time = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let mut options = Options {
        cap: 10.0,
        runs: 5,
        models: Vec::new(),
        scenes: Vec::new(),
        out: PathBuf::from(format!("../../target/live-calls/{time}")),
        replay: false,
    };
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let value = args
            .next()
            .with_context(|| format!("{arg} takes a value\n{USAGE}"))?;
        match arg.as_str() {
            "--cap" => options.cap = value.parse()?,
            "--runs" => options.runs = value.parse()?,
            "--model" => {
                let model = MODELS.into_iter().find(|model| model.name == value);
                options
                    .models
                    .push(model.with_context(|| format!("no model {value}"))?);
            }
            "--scene" => {
                let scene = Scene::ALL.into_iter().find(|scene| scene.name() == value);
                options
                    .scenes
                    .push(scene.with_context(|| format!("no scene {value}"))?);
            }
            "--out" => options.out = value.into(),
            "--replay" => (options.out, options.replay) = (value.into(), true),
            _ => bail!("no option {arg}\n{USAGE}"),
        }
    }
    if options.runs < ALWAYS {
        bail!("{ALWAYS} runs are the least that tell drift from variation");
    }
    if !options.cap.is_finite() || options.cap < 0.0 {
        bail!("the cap is an amount in US dollars");
    }
    if options.models.is_empty() {
        options.models = MODELS.to_vec();
    }
    if options.scenes.is_empty() {
        options.scenes = Scene::ALL.to_vec();
    }
    Ok(options)
}

/// `show FILE...` and `compare DIR DIR`, which make no calls. `None` is neither.
fn read_only(args: &[String]) -> Option<Result<String>> {
    match args {
        [show, files @ ..] if show == "show" && !files.is_empty() => {
            let shown = files.iter().map(|file| {
                let text = std::fs::read_to_string(file).with_context(|| file.clone())?;
                let call = Call::from_text(&text).with_context(|| file.clone())?;
                Ok(format!("{file}\n{}", show::show(&call)))
            });
            let shown: Result<Vec<_>> = shown.collect();
            Some(shown.map(|shown| shown.join("\n")))
        }
        [compare, a, b] if compare == "compare" => Some((|| {
            let (a, b) = (versions::read(a.as_ref())?, versions::read(b.as_ref())?);
            Ok(versions::versions(&a, &b))
        })()),
        _ => None,
    }
}

/// What the calls may cost and have cost, in US dollars, by the clock and the rate of
/// each model. A call holds what it could cost at most until it ended.
struct Budget {
    cap: f64,
    spent: Mutex<f64>,
}

impl Budget {
    fn add(&self, cost: f64) {
        *self.spent.lock().unwrap_or_else(PoisonError::into_inner) += cost;
    }

    /// Holds `cost`, or returns false where that would pass the cap.
    fn hold(&self, cost: f64) -> bool {
        let mut spent = self.spent.lock().unwrap_or_else(PoisonError::into_inner);
        let fits = *spent + cost <= self.cap;
        if fits {
            *spent += cost;
        }
        fits
    }
}

/// What the check of one scene with one model came to.
struct Checked {
    failed: bool,
    text: String,
    /// The facts that varied, for the report file.
    varied: String,
}

/// The real calls of one scene.
#[derive(Default)]
struct Calls {
    valid: Vec<Call>,
    /// Why the check fails, whatever the valid ones show.
    wrong: Vec<String>,
    /// The ones that never reached what they test, which were made again.
    void: Vec<String>,
}

/// Makes the real calls of `scene`, or reads them.
async fn calls(
    model: &Model,
    scene: Scene,
    options: &Options,
    budget: &Budget,
    lines: &Semaphore,
) -> Result<Calls> {
    let mut calls = Calls::default();
    let file = |run: usize| {
        let name = format!("{}.{}.{run}.txt", model.name, scene.name());
        options.out.join(name)
    };
    for run in 0.. {
        let call = if options.replay {
            if !file(run).exists() {
                break;
            }
            Call::from_text(&std::fs::read_to_string(file(run))?)?
        } else {
            if calls.valid.len() == options.runs || run == options.runs * 2 {
                break;
            }
            let _line = lines.acquire().await?;
            let max_duration = longest(scene);
            let most = model.per_minute * max_duration.as_secs_f64() / 60.0;
            if !budget.hold(most) {
                let why = format!("the cap of ${} stopped it", options.cap);
                calls.wrong.push(why);
                break;
            }
            let call = model.real(scene).await;
            let lasted = call.as_ref().map_or(max_duration, |call| call.lasted);
            budget.add(model.per_minute * lasted.min(max_duration).as_secs_f64() / 60.0 - most);
            let call = call?;
            std::fs::write(file(run), call.to_text())?;
            call
        };
        let broken = call
            .broken
            .iter()
            .map(|law| format!("call {run} broke {law}"));
        calls.wrong.extend(broken);
        match &call.invalid {
            Some(why) => calls.void.push(format!("call {run} tests nothing: {why}")),
            None => calls.valid.push(call),
        }
    }
    Ok(calls)
}

/// Compares the fake of `model` in `scene` with the real `calls` of it, given what
/// `every` valid call of the model showed.
async fn check(
    model: &Model,
    scene: Scene,
    options: &Options,
    calls: Calls,
    every: &[Shown],
) -> Result<Checked> {
    let mut failed = !calls.wrong.is_empty();
    let count = calls.valid.len();
    let mut text = format!("{} {}: {count} calls", model.name, scene.name());
    for line in calls.wrong.iter().chain(&calls.void) {
        write!(text, "\n  {line}")?;
    }
    let enough = if options.replay { ALWAYS } else { options.runs };
    if count < enough {
        failed = true;
        write!(text, "\n  NOT CHECKED: {count} valid calls are too few")?;
        return Ok(Checked {
            failed,
            text,
            varied: String::new(),
        });
    }
    let real: Vec<_> = calls.valid.iter().map(Shown::of).collect();
    let fake = model.faked(scene, |script| script).await?;
    if let Some(why) = &fake.invalid {
        failed = true;
        write!(text, "\n  the fake tests nothing: {why}")?;
    }
    for law in &fake.broken {
        failed = true;
        write!(text, "\n  the fake broke {law}")?;
    }
    let found = drift(&Shown::of(&fake), &real, every);
    for drift in &found {
        match known(model, scene, drift) {
            Some(known) => write!(text, "\n  known: {drift} ({})", known.reason)?,
            None => {
                failed = true;
                write!(text, "\n  DRIFT: {drift}")?;
            }
        }
    }
    for plant in PLANTS
        .iter()
        .filter(|plant| plant.scene == scene && plant.fits(model.fake))
    {
        let wrong = model
            .faked(scene, |script| script.change(plant.change()))
            .await?;
        let planted: BTreeSet<Drift> = drift(&Shown::of(&wrong), &real, every);
        match planted.difference(&found).next() {
            Some(drift) => write!(
                text,
                "\n  caught a planted mistake, {}: {drift}",
                plant.says
            )?,
            None => {
                failed = true;
                write!(text, "\n  MISSED a planted mistake: {}", plant.says)?;
            }
        }
    }
    let mut rates = String::new();
    for (fact, (shown, of)) in varied(&real) {
        let faked = if Shown::of(&fake).shows(&fact) {
            "fake too"
        } else {
            "not the fake"
        };
        writeln!(rates, "  {shown} of {of}, {faked}: {fact}")?;
    }
    Ok(Checked {
        failed,
        text,
        varied: rates,
    })
}

async fn run(options: &Options) -> Result<bool> {
    if !options.replay {
        for model in &options.models {
            if std::env::var(model.key()).is_err() {
                bail!(
                    "{} is not set, so {} would be skipped",
                    model.key(),
                    model.name
                );
            }
        }
        std::fs::create_dir_all(&options.out)?;
    }
    let budget = Budget {
        cap: options.cap,
        spent: Mutex::new(0.0),
    };
    let lines = Semaphore::new(8);
    let models = options.models.iter().map(async |model| {
        let tells = |scene: &&Scene| model.skips(**scene).is_none();
        let scenes: Vec<_> = options.scenes.iter().filter(tells).collect();
        let made = scenes.iter();
        let calls = made.map(|scene| calls(model, **scene, options, &budget, &lines));
        let calls = join_all(calls).await;
        let made = calls.iter().flatten().flat_map(|calls| &calls.valid);
        let every: Vec<_> = made.map(Shown::of).collect();
        let checks = scenes.into_iter().zip(calls).map(async |(scene, calls)| {
            let checked = check(model, *scene, options, calls?, &every).await;
            checked.with_context(|| format!("{} {}", model.name, scene.name()))
        });
        join_all(checks).await
    });
    let (mut passed, mut report) = (true, String::new());
    for model in &options.models {
        for scene in &options.scenes {
            if let Some(why) = model.skips(*scene) {
                println!("{} {}: not checked, {why}", model.name, scene.name());
            }
        }
    }
    for checked in join_all(models).await.into_iter().flatten() {
        let checked = checked.unwrap_or_else(|error| Checked {
            failed: true,
            text: format!("NOT CHECKED: {error:#}"),
            varied: String::new(),
        });
        passed &= !checked.failed;
        println!("{}", checked.text);
        writeln!(report, "{}\n{}", checked.text, checked.varied)?;
    }
    std::fs::write(options.out.join("report.txt"), report)?;
    let spent = *budget.spent.lock().unwrap_or_else(PoisonError::into_inner);
    println!("calls and report: {}", options.out.display());
    println!("cost at most ${spent:.2} of ${}", options.cap);
    Ok(passed)
}

/// Compares the fakes with their providers as `RIG_LIVE_CHECK` says. It fails where
/// they differ, and where a model or a scene was left out.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "calls OpenAI and Gemini, which costs money: set RIG_LIVE_CHECK, as the README says"]
async fn the_fakes_do_what_their_providers_do() -> Result<()> {
    let args = std::env::var(OPTIONS).with_context(|| format!("{OPTIONS} is not set\n{USAGE}"))?;
    let args: Vec<_> = args.split_whitespace().map(str::to_owned).collect();
    if args.iter().any(|arg| arg == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    if let Some(read) = read_only(&args) {
        println!("{}", read?);
        return Ok(());
    }
    let options = options(args)?;
    let chosen = |model: &Model| options.models.iter().any(|of| of.name == model.name);
    let whole = MODELS.iter().all(chosen)
        && Scene::ALL
            .iter()
            .all(|scene| options.scenes.contains(scene));
    match (run(&options).await?, whole) {
        (true, true) => println!("PASS: every fake does what its provider does"),
        (true, false) => println!("PARTIAL: nothing wrong, but models or scenes were left out"),
        (false, _) => bail!("FAIL"),
    }
    Ok(())
}
