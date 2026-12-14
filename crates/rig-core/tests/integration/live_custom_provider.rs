//! A voice machine written outside rig-core shares its admission and close
//! rules through `live::admitted`, `live::closed` and `LiveError::from_close`.

use std::num::NonZeroU64;
use std::ops::ControlFlow;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use rig_core::kit::{Manual, Memory};
use rig_core::link::{Close, Recv};
use rig_core::live::{
    AudioRoute, CallClosed, CallEnd, CommandId, LiveControl, LiveError, LiveEvent, LiveInput,
    LiveLane, LiveMedia, LiveSocket, admitted, closed,
};
use rig_core::session::{Clock, Input, LinkSession, Machine, Tx};

/// Sends a start frame, is ready at the peer's `ready`, and owes one call it fails at the close.
#[derive(Default)]
struct Custom {
    ready: bool,
}

impl Machine for Custom {
    type Link = LiveSocket;
    type Command = LiveInput;
    type Event = LiveEvent;

    fn step(
        &mut self,
        _now: Duration,
        input: Input<LiveInput, LiveSocket>,
        out: &mut Tx<LiveSocket, LiveEvent>,
    ) -> Result<ControlFlow<()>, rig_core::ProviderError> {
        match input {
            Input::Opened(_) => out.send(LiveLane::Control, "start".to_owned())?,
            Input::Frame(_, frame) if frame == "ready" && !self.ready => {
                self.ready = true;
                let (session, model) = (None, "custom".to_owned());
                let (input, output) = (None, None);
                out.emit(LiveEvent::Ready {
                    session,
                    model,
                    input,
                    output,
                })?;
                out.emit(LiveEvent::ReplyStarted { reply: 1 })?;
                out.emit(LiveEvent::ToolCall {
                    reply: 1,
                    call: "owed".into(),
                    name: "lookup".into(),
                    arguments: "{}".into(),
                })?;
            }
            Input::Command(command) => {
                if !admitted(AudioRoute::Events, self.ready, &command, out)? {
                    return Ok(ControlFlow::Continue(()));
                }
                match command {
                    LiveInput::Media(LiveMedia::Audio(_)) => {
                        out.send(LiveLane::Audio, "audio".to_owned())?;
                    }
                    LiveInput::Control(_, LiveControl::Close) => out.close(None),
                    _ => {}
                }
            }
            Input::Closed(close) if self.ready => {
                let error = LiveError::from_close(close.as_ref());
                out.emit(LiveEvent::ToolCallEnded {
                    reply: 1,
                    call: "owed".to_owned(),
                    end: CallEnd::Closed {
                        why: CallClosed::Session(error),
                        unsent: false,
                    },
                })?;
                return closed(close, out);
            }
            Input::Closed(close) => return closed(close, out),
            Input::Failed(error) => return Err(error),
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

struct Bench {
    session: LinkSession<Custom>,
    link: Memory<LiveSocket>,
    clock: Manual,
}

impl Bench {
    fn open() -> Self {
        let (link, clock) = (Memory::default(), Manual::default());
        let session = LinkSession::from_opened(Custom::default(), link.folded());
        let mut bench = Self {
            session,
            link,
            clock,
        };
        let _opened = bench.turn();
        bench
    }

    fn ready(&mut self) {
        let events = self.read(Recv::Frame(LiveLane::Control, "ready".into())).1;
        assert!(
            matches!(events.as_slice(), [LiveEvent::Ready {..}, LiveEvent::ReplyStarted {reply: 1}, LiveEvent::ToolCall {reply: 1, call, ..}] if call == "owed")
        );
    }

    fn turn(&mut self) -> Poll<Result<ControlFlow<()>, rig_core::ProviderError>> {
        let mut cx = Context::from_waker(Waker::noop());
        self.session.poll_turn(&mut cx, &self.clock)
    }

    fn ask(&mut self, input: LiveInput) -> Vec<LiveEvent> {
        let asked = self.session.command(self.clock.now(), input);
        assert!(matches!(asked, Ok(ControlFlow::Continue(()))), "{asked:?}");
        let _ = self.turn();
        std::iter::from_fn(|| self.session.event()).collect()
    }

    fn read(
        &mut self,
        frame: Recv<String, LiveLane>,
    ) -> (
        Poll<Result<ControlFlow<()>, rig_core::ProviderError>>,
        Vec<LiveEvent>,
    ) {
        self.link.script().inbound.push_back(frame);
        let turned = self.turn();
        (
            turned,
            std::iter::from_fn(|| self.session.event()).collect(),
        )
    }

    fn sent(&self) -> Vec<String> {
        let sent = self.link.script().sent.clone();
        sent.into_iter().map(|(_, frame)| frame).collect()
    }
}

#[test]
fn live_custom_provider_shares_admission_and_close_rules() {
    let command = CommandId::new(NonZeroU64::MIN);
    let audio = || LiveInput::Media(LiveMedia::Audio(vec![0; 4].into()));
    let mut bench = Bench::open();
    // Before Ready: control is refused by command, media is an error, an activity mark is taken.
    let text = LiveInput::Control(command, LiveControl::Text("hi".into()));
    let refused = LiveEvent::Refused {
        command,
        error: LiveError::NotReady,
    };
    assert_eq!(bench.ask(text), [refused]);
    assert_eq!(bench.ask(audio()), [LiveEvent::Error(LiveError::NotReady)]);
    let activity = LiveInput::Media(LiveMedia::Activity(rig_core::live::Activity::Started));
    assert_eq!(bench.ask(activity), []);
    bench.ready();
    assert_eq!(bench.ask(audio()), []);
    let track = LiveInput::Media(LiveMedia::Track(vec![0; 4].into()));
    let told = bench.ask(track);
    assert!(matches!(
        told.as_slice(),
        [LiveEvent::Error(LiveError::Unsupported(_))]
    ));
    assert_eq!(bench.sent(), ["start", "audio"]);

    // A normal close and one with no frame end with no error; another status is told first.
    let failed = |code: u64, reason: &str| LiveEvent::ToolCallEnded {
        reply: 1,
        call: "owed".to_owned(),
        end: CallEnd::Closed {
            why: CallClosed::Session(LiveError::Closed {
                code,
                reason: reason.to_owned(),
            }),
            unsent: false,
        },
    };
    let abnormal = Close::new(1011, "overloaded");
    let cases = [
        (Some(Close::new(1000, "bye")), vec![failed(1000, "bye")]),
        (None, vec![failed(1006, "connection closed")]),
        (
            Some(abnormal),
            vec![
                failed(1011, "overloaded"),
                LiveEvent::Error(LiveError::Closed {
                    code: 1011,
                    reason: "overloaded".into(),
                }),
            ],
        ),
    ];
    for (close, expected) in cases {
        let mut bench = Bench::open();
        bench.ready();
        let (turned, told) = bench.read(Recv::Closed(close));
        assert!(
            matches!(turned, Poll::Ready(Ok(ControlFlow::Break(())))),
            "{turned:?}"
        );
        assert_eq!(told, expected);
    }
}
