//! Sends what the person says to a picked agent, once, and follows its answer.

use std::pin::Pin;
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
/// How long a link may be away before the answer is given up.
const AWAY: Duration = Duration::from_secs(10);

type Asking = Pin<Box<dyn Future<Output = Result<Reply, Lost>> + Send>>;

/// How the agents of this machine and of the others are asked.
#[derive(Resource, Clone)]
pub(crate) struct Reach {
    ask: Arc<dyn Fn(Request) -> Asking + Send + Sync>,
    runtime: Handle,
}

impl Reach {
    /// Over the links of `node`, and here through `client`.
    pub(crate) fn new(node: PairedNode, client: Client, runtime: Handle) -> Self {
        Self::over(node.id(), client, runtime, move |id| node.link_to(id))
    }

    /// The same for the machine `own`, whose links `link_to` finds.
    fn over(
        own: String,
        client: Client,
        runtime: Handle,
        link_to: impl Fn(&str) -> Option<Link> + Send + Sync + 'static,
    ) -> Self {
        let ask = move |request: Request| -> Asking {
            let (own, client) = (own.clone(), client.clone());
            let link = link_to(&request.target.node);
            Box::pin(async move {
                if request.target.node == own {
                    return Ok(client.request(own, request).await);
                }
                let link = link.ok_or(Lost::Unsent)?;
                link.request(request).await.map_err(|_| Lost::Unknown)
            })
        };
        Self {
            ask: Arc::new(ask),
            runtime,
        }
    }

    /// Asks once.
    pub(crate) async fn ask(&self, request: Request) -> Result<Reply, Lost> {
        (self.ask)(request).await
    }
}

/// What a page picks, and whom it shows as picked. Clones are one.
#[derive(Resource, Clone, Default)]
pub(crate) struct Choice(Arc<Mutex<Chosen>>);

#[derive(Default)]
struct Chosen {
    picked: Option<Partner>,
    now: Option<Target>,
    wake: Option<Wake>,
}

impl Choice {
    fn lock(&self) -> MutexGuard<'_, Chosen> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The person picked `target`, which they know as `name`.
    pub(crate) fn pick(&self, target: Target, name: String) {
        let Target {
            node,
            session,
            agent,
        } = target;
        let mut chosen = self.lock();
        chosen.picked = Some(Partner {
            node,
            session,
            agent,
            name,
        });
        if let Some(wake) = &chosen.wake {
            wake.wake();
        }
    }

    /// Whom the person talks to.
    pub(crate) fn now(&self) -> Option<Target> {
        self.lock().now.clone()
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
type Told = (Entity, Option<Answer>);

#[derive(Resource)]
struct Line(Sender<Told>, Mutex<Receiver<Told>>);

pub(crate) fn add(app: &mut App) {
    let (tell, told) = channel();
    app.register_type::<Companion>()
        .init_resource::<Companion>()
        .init_resource::<Choice>()
        .insert_resource(Line(tell, Mutex::new(told)))
        .add_systems(
            PreUpdate,
            (choose, leave.run_if(resource_changed::<Companion>), hear).chain(),
        )
        .add_systems(PostUpdate, send);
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
    let is_33 = |it: &Partner| {
        (&it.node, &it.session, &it.agent) == (&node.node, &node.session, &ORCHESTRATOR_ID.0)
    };
    if let Some(picked) = chosen.picked.take() {
        companion.set_if_neq(Companion(Some(picked).filter(|it| !is_33(it))));
    }
    let now = companion.0.as_ref().map(target);
    chosen.now = Some(now.unwrap_or_else(|| Target {
        node: node.node.clone(),
        session: node.session.clone(),
        agent: ORCHESTRATOR_ID.0.clone(),
    }));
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
fn leave(under: Query<&Under>) {
    for words in &under {
        words.left.store(true, Ordering::SeqCst);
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
        let left = companion.0.as_ref() != Some(&words.to);
        let left = Arc::new(AtomicBool::new(left));
        commands.entity(entity).insert(Under { left: left.clone() });
        let (tell, wake) = (line.0.clone(), wake.clone());
        let tell = move |answer| {
            let _ = tell.send((entity, answer));
            wake.wake();
        };
        let Some(reach) = &reach else {
            let why = "not sent, as another rig on this machine has the links";
            tell(Some(Answer::Failed(why.to_owned())));
            continue;
        };
        let (ask, to, text) = (reach.ask.clone(), target(&words.to), words.text.clone());
        reach
            .runtime
            .spawn(async move { tell(carry(&*ask, to, text, &left, &tell).await) });
    }
}

/// Sends `text` and follows the answer until it is whole. None if the person
/// turned away from it.
async fn carry(
    ask: &(dyn Fn(Request) -> Asking + Send + Sync),
    target: Target,
    text: String,
    left: &AtomicBool,
    tell: &(impl Fn(Option<Answer>) + Sync),
) -> Option<Answer> {
    let failed = |why: &str| Some(Answer::Failed(why.to_owned()));
    let id = uuid::Uuid::new_v4().to_string();
    let op = Op::Submit {
        id: id.clone(),
        text,
        from: Origin::Person,
        queue: false,
    };
    let sent = Request {
        target: target.clone(),
        op,
    };
    // Once. Words that did not arrive would else start work when nobody waits
    // for it any more.
    match ask(sent).await {
        Ok(Reply::Accepted { .. }) => {}
        Ok(Reply::Rejected(Reject::Uncertain)) | Err(Lost::Unknown) => {
            return failed("it is not known whether that arrived. Look there before you repeat it");
        }
        Err(Lost::Unsent) => return failed("not sent, as the machine is not reachable"),
        Ok(Reply::Rejected(Reject::Missing)) => return failed("not sent, as it is closed"),
        Ok(Reply::Rejected(Reject::Denied)) => return failed("not sent, as it is not allowed"),
        Ok(Reply::Rejected(Reject::Busy)) => return failed("not sent, as it has too much to do"),
        Ok(_) => return failed("not sent, as it did not take that in"),
    }
    let mut reader = Reader::new(target.clone());
    let (mut pause, mut seen, mut so_far) = (SOON, Instant::now(), String::new());
    while !left.load(Ordering::SeqCst) {
        let asked = reader.next();
        match ask(asked.clone()).await {
            Ok(Reply::Rejected(Reject::Missing | Reject::Denied)) => {
                return failed("it took that in, and is closed now");
            }
            Ok(Reply::Rejected(_)) => seen = Instant::now(),
            Ok(reply) => {
                seen = Instant::now();
                if reader.take(&asked, reply).is_none() {
                    reader = Reader::new(target.clone());
                }
                match answer(reader.rows(), &id, reader.turn().is_some()) {
                    Some(Answer::Saying(text)) => {
                        pause = pause.saturating_mul(2).min(LATE);
                        if text != so_far {
                            (pause, so_far) = (SOON, text.clone());
                            tell(Some(Answer::Saying(text)));
                        }
                    }
                    Some(over) => return Some(over),
                    None => pause = pause.saturating_mul(2).min(LATE),
                }
            }
            Err(_) if seen.elapsed() > AWAY => {
                return failed("it took that in, and then the link was lost. Look there");
            }
            Err(_) => {}
        }
        tokio::time::sleep(pause).await;
    }
    None
}

/// What `rows` have of the answer to the message `id`, if anything. It ends
/// where somebody else says something, so that no other answer passes for it.
fn answer(rows: &[Row], id: &str, works: bool) -> Option<Answer> {
    let at = rows
        .iter()
        .position(|row| row.sent.as_deref() == Some(id))?;
    let mut rows = rows.get(at..)?.iter();
    match rows.next()?.kind {
        RowKind::Kept => {
            let why = "it began anew, and takes that in with your next message";
            return Some(Answer::Failed(why.to_owned()));
        }
        RowKind::Waiting => return None,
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
    let over = next || !works;
    match (text.is_empty(), notice) {
        (false, _) if over => Some(Answer::Said(text)),
        (false, _) => Some(Answer::Saying(text)),
        (true, Some(notice)) if over => Some(Answer::Failed(notice.to_owned())),
        (true, _) if next => {
            let why = "it answered that together with what was said next. Look there";
            Some(Answer::Failed(why.to_owned()))
        }
        // Its turn has nothing yet, or is about to begin.
        (true, _) => None,
    }
}

#[cfg(test)]
mod tests;
