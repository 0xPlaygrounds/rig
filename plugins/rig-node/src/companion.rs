//! Sends what the person says to a picked agent, once, and follows its answer.

use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use rig_harness::companion::{Companion, Partner, Reply as Answer, Words};
use rig_harness::prelude::*;
use rig_harness::roster::ORCHESTRATOR_ID;
use rig_nodes::{
    Link, Lost, Op, Origin, PairedNode, Reader, Reject, Reply, Request, Row, RowKind, Target,
};
use tokio::runtime::Handle;

use crate::Client;

/// How soon the agent is asked again while its answer grows, and at most.
const SOON: Duration = Duration::from_millis(150);
const LATE: Duration = Duration::from_millis(400);
/// How long nothing may come of words that arrived before the person is told.
const PATIENCE: Duration = Duration::from_secs(10);

/// The most that words take as JSON to go to another machine: what a request
/// may have, less what else is in it.
const LONGEST: usize = 63 * 1024;

/// How the agents of this machine and of the others are asked.
#[derive(Resource, Clone)]
pub(crate) struct Reach {
    own: String,
    client: Client,
    link_to: Arc<dyn Fn(&str) -> Option<Arc<Link>> + Send + Sync>,
    runtime: Handle,
    patience: Duration,
}

impl Reach {
    /// Over the links of `node`, and here through `client`.
    pub(crate) fn new(node: PairedNode, client: Client, runtime: Handle) -> Self {
        Self {
            own: node.id(),
            client,
            link_to: Arc::new(move |id| node.link_to(id).map(Arc::new)),
            runtime,
            patience: PATIENCE,
        }
    }

    /// Asks once. The target of another machine names the pairing with it, so what
    /// was meant for one that is over finds no link.
    pub(crate) async fn ask(&self, mut request: Request) -> Result<Reply, Lost> {
        if request.target.node == self.own {
            return Ok(self.client.request(self.own.clone(), request).await);
        }
        let link = (self.link_to)(&request.target.node).ok_or(Lost::Unsent)?;
        request.target.node = link.peer();
        link.request(request).await.map_err(|_| Lost::Unknown)
    }
}

/// What a page picks, and whom it shows as picked. Clones are one.
#[derive(Resource, Clone, Default)]
pub(crate) struct Choice(Arc<Mutex<Chosen>>);

#[derive(Default)]
struct Chosen {
    picked: Option<Partner>,
    /// None when nobody is picked.
    now: Option<Target>,
    /// Agent 33 of this session, whether or not there is one.
    agent_33: Option<Target>,
    wake: Option<Wake>,
}

impl Choice {
    fn lock(&self) -> MutexGuard<'_, Chosen> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The person picked `target`, which they know as `name`.
    pub(crate) fn pick(&self, target: Target, name: String) {
        let mut chosen = self.lock();
        chosen.picked = Some(Partner {
            node: target.node,
            session: target.session,
            agent: target.agent,
            name,
        });
        if let Some(wake) = &chosen.wake {
            wake.wake();
        }
    }

    /// Whom the person talks to: the agent they picked, also if it is gone, or
    /// else agent 33 if it is `listed`.
    pub(crate) fn now(&self, listed: impl Fn(&Target) -> bool) -> Option<Target> {
        let chosen = self.lock();
        let agent_33 = chosen.agent_33.as_ref().filter(|it| listed(it));
        chosen.now.as_ref().or(agent_33).cloned()
    }
}

/// Words on their way.
#[derive(Component)]
struct Under {
    /// The person turned to another agent, or said something else since. Only a
    /// failure to arrive is told then.
    left: Arc<AtomicBool>,
}

/// What came of words. None once nothing more does.
#[derive(Resource)]
struct Line(
    Sender<(Entity, Option<Answer>)>,
    Mutex<Receiver<(Entity, Option<Answer>)>>,
);

pub(crate) fn add(app: &mut App) {
    let (tell, told) = channel();
    app.register_type::<Companion>()
        .init_resource::<Companion>()
        .init_resource::<Choice>()
        .insert_resource(Line(tell, Mutex::new(told)))
        .add_systems(PreUpdate, (choose, leave, hear).chain())
        .add_systems(PostUpdate, send)
        .add_command(
            "talk-to-33",
            "Have the fox and the voice talk to agent 33 of this rig again",
            |_: In<NoArgs>, mut companion: ResMut<Companion>| companion.pick(None),
        );
}

/// Takes what the page picked, and tells it who is.
fn choose(
    choice: Res<Choice>,
    node: Option<Res<crate::Node>>,
    wake: Res<Wake>,
    mut companion: ResMut<Companion>,
) {
    let Some(node) = node else { return };
    let mut chosen = choice.lock();
    chosen.wake.get_or_insert_with(|| wake.clone());
    let agent_33 = Target {
        node: node.node.clone(),
        session: node.session.clone(),
        agent: ORCHESTRATOR_ID.0.clone(),
    };
    if let Some(picked) = chosen.picked.take() {
        let picked = Some(picked).filter(|it| target(it) != agent_33);
        companion.pick(picked);
    }
    chosen.now = companion.partner().map(target);
    chosen.agent_33 = Some(agent_33);
}

fn target(partner: &Partner) -> Target {
    Target {
        node: partner.node.clone(),
        session: partner.session.clone(),
        agent: partner.agent.clone(),
    }
}

/// Nothing that was said before the person turned to another agent is answered
/// here, also if they turn back.
fn leave(under: Query<(&Words, &Under)>, companion: Res<Companion>) {
    for (words, under) in &under {
        if !companion.has_begun(words) {
            under.left.store(true, Ordering::SeqCst);
        }
    }
}

/// Takes what came of words.
fn hear(mut line: ResMut<Line>, mut words: Query<(&mut Answer, &Under)>, mut commands: Commands) {
    let told = line.1.get_mut().unwrap_or_else(PoisonError::into_inner);
    for (entity, answer) in told.try_iter() {
        let Ok((mut now, under)) = words.get_mut(entity) else {
            continue;
        };
        match answer {
            Some(answer) if matches!(answer, Answer::Failed(_)) => *now = answer,
            Some(answer) if !under.left.load(Ordering::SeqCst) => *now = answer,
            _ => commands.entity(entity).despawn(),
        }
    }
}

/// Sends words that are new. What came before them is not followed any more.
fn send(
    new: Query<(Entity, &Words), Without<Under>>,
    old: Query<(Entity, &Answer, &Under)>,
    reach: Option<Res<Reach>>,
    home: Option<Res<RigHome>>,
    companion: Res<Companion>,
    line: Res<Line>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    for (entity, words) in &new {
        for (entity, answer, under) in &old {
            under.left.store(true, Ordering::SeqCst);
            if answer.is_over() {
                commands.entity(entity).try_despawn();
            }
        }
        let left = !companion.has_begun(words);
        let left = Arc::new(AtomicBool::new(left));
        commands.entity(entity).insert(Under { left: left.clone() });
        let (tell, wake) = (line.0.clone(), wake.clone());
        let tell = move |answer| {
            let _ = tell.send((entity, answer));
            wake.wake();
        };
        let file = home.as_ref().map(|home| home.0.node().join("not-sent.txt"));
        let Some(reach) = &reach else {
            let why = "another rig on this machine has the links";
            tell(Some(unsent(file.as_deref(), &words.text, why)));
            continue;
        };
        let size = serde_json::to_string(&words.text).map_or(usize::MAX, |it| it.len());
        if words.to.node != reach.own && size > LONGEST {
            let why = "it is too long for another machine";
            tell(Some(unsent(file.as_deref(), &words.text, why)));
            continue;
        }
        let (reach, to, text) = (Reach::clone(reach), target(&words.to), words.text.clone());
        let runtime = reach.runtime.clone();
        runtime.spawn(async move { tell(carry(&reach, to, text, file, &left, &tell).await) });
    }
}

/// Words that were not sent, and why. They are kept in `file`, as the person can
/// have said them and have them nowhere else.
fn unsent(file: Option<&Path>, text: &str, why: &str) -> Answer {
    let mut options = std::fs::File::options();
    options.create(true).append(true).mode(0o600);
    let kept = file.filter(|file| {
        let file = options.open(file);
        file.is_ok_and(|mut file| writeln!(file, "{text}").is_ok())
    });
    let kept = kept.map_or_else(String::new, |file| format!(". It is in {}", file.display()));
    Answer::Failed(format!("not sent, as {why}{kept}"))
}

/// Sends `text` and follows the answer until it is whole. None if the person
/// turned away from it.
async fn carry(
    reach: &Reach,
    target: Target,
    text: String,
    file: Option<PathBuf>,
    left: &AtomicBool,
    tell: &(impl Fn(Option<Answer>) + Sync),
) -> Option<Answer> {
    let failed = |why: &str| Some(Answer::Failed(why.to_owned()));
    let unsent = |why: &str| Some(unsent(file.as_deref(), &text, why));
    let id = uuid::Uuid::new_v4().to_string();
    let op = Op::Submit {
        id: id.clone(),
        text: text.clone(),
        from: Origin::Person,
        queue: false,
    };
    let sent = Request {
        target: target.clone(),
        op,
    };
    // Once. Words that did not arrive would else start work when nobody waits
    // for it any more.
    let accepted = match reach.ask(sent).await {
        Ok(Reply::Accepted { through }) => through,
        Ok(Reply::Rejected(Reject::Uncertain)) | Err(Lost::Unknown) => {
            return failed("it is not known whether that arrived. Look there before you repeat it");
        }
        Err(Lost::Unsent) => return unsent("the machine is not reachable"),
        Ok(Reply::Rejected(Reject::Missing)) => return unsent("it is closed"),
        Ok(Reply::Rejected(Reject::Denied)) => return unsent("it is not allowed"),
        Ok(Reply::Rejected(Reject::Busy)) => return unsent("it has too much to do"),
        Ok(_) => return unsent("it did not take that in"),
    };
    let mut reader = Reader::new(target);
    let (mut pause, mut good, mut so_far) = (SOON, Instant::now(), String::new());
    // Its turn was seen to run.
    let mut ran = false;
    // Since when it is at something else, until the person is told.
    let mut waits = Some(Instant::now());
    let mut older = None;
    while !left.load(Ordering::SeqCst) {
        let asked = older.take().unwrap_or_else(|| reader.next());
        let why = match reach.ask(asked.clone()).await {
            Ok(Reply::Rejected(Reject::Missing | Reject::Denied)) => {
                return failed("it took that in, and is closed now");
            }
            Ok(Reply::Rejected(_)) => "it took that in, and cannot be read now. Look there",
            Err(_) => "it took that in, and then the link was lost. Look there",
            Ok(reply) => {
                if reader.take(&asked, reply).is_none() {
                    reader = Reader::new(reader.target().clone());
                }
                let works = reader.turn().is_some();
                let found = answer(reader.rows(), &id, works);
                if works && !matches!(found, Found::Nowhere) {
                    good = Instant::now();
                }
                match found {
                    Found::Nowhere => {
                        // Newer rows can have left it out.
                        let at = reader
                            .at()
                            .filter(|at| at.run != accepted.run || at.at >= accepted.at);
                        older = at.and_then(|_| reader.older());
                        if older.is_some() {
                            continue;
                        }
                        "it took that in, and what came of it is not found here. Look there"
                    }
                    // A turn goes on before it, or hangs.
                    Found::Waits if works => {
                        if waits.take_if(|it| it.elapsed() > reach.patience).is_some() {
                            let why = "it took that in, and is still at something else. Look there";
                            tell(Some(Answer::Delayed(why.to_owned())));
                        }
                        tokio::time::sleep(pause).await;
                        pause = pause.saturating_mul(2).min(LATE);
                        continue;
                    }
                    Found::Waits => "it took that in, and has not begun with it. Look there",
                    Found::Nothing if ran && !works => {
                        return failed("it took that in, and gave no answer");
                    }
                    Found::Nothing => {
                        ran = works;
                        "it took that in, and gave no answer. Look there"
                    }
                    Found::SoFar(text) => {
                        if text != so_far {
                            (pause, so_far) = (SOON, text.clone());
                            tell(Some(Answer::Saying(text)));
                        }
                        "it took that in, and has not ended. Look there"
                    }
                    Found::End(answer) => return Some(answer),
                }
            }
        };
        if good.elapsed() > reach.patience {
            return failed(why);
        }
        tokio::time::sleep(pause).await;
        pause = pause.saturating_mul(2).min(LATE);
    }
    None
}

/// What the rows of an agent have of the answer to a message.
#[derive(Debug, PartialEq)]
enum Found {
    /// Not even the message.
    Nowhere,
    /// The agent has not taken it into a turn.
    Waits,
    Nothing,
    SoFar(String),
    End(Answer),
}

/// What `rows` have of the answer to the message `id`. It ends where somebody
/// else says something, so that no other answer passes for it.
fn answer(rows: &[Row], id: &str, works: bool) -> Found {
    let failed = |why: &str| Found::End(Answer::Failed(why.to_owned()));
    let mut rows = rows
        .iter()
        .skip_while(|row| row.sent.as_deref() != Some(id));
    let Some(mine) = rows.next() else {
        return Found::Nowhere;
    };
    match mine.kind {
        RowKind::Waiting => return Found::Waits,
        RowKind::Kept => {
            return failed("it began anew, and takes that in with your next message");
        }
        // Its turn failed, and this note gives the message back. Only its first
        // line says why.
        RowKind::Notice => return failed(mine.text.lines().next().unwrap_or_default()),
        _ => {}
    }
    let (mut said, mut notice, mut next) = (Vec::new(), None, false);
    for row in rows {
        match row.kind {
            RowKind::Agent => said.push(row.text.as_str()),
            RowKind::Notice => notice = Some(row.text.as_str()),
            RowKind::Tool | RowKind::Waiting | RowKind::Summary => {}
            RowKind::User | RowKind::Report | RowKind::Kept => {
                next = true;
                break;
            }
        }
    }
    let text = said.join("\n");
    match (text.is_empty(), next || !works, notice) {
        (false, true, _) => Found::End(Answer::Said(text)),
        (false, false, _) => Found::SoFar(text),
        (true, true, Some(notice)) => failed(notice),
        (true, ..) if next => {
            failed("it answered that together with what was said next. Look there")
        }
        (true, ..) => Found::Nothing,
    }
}

#[cfg(test)]
mod tests;
#[cfg(feature = "trial")]
pub mod trial;
