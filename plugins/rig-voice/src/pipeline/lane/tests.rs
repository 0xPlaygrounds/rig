use std::cell::RefCell;
use std::rc::Rc;

use futures::channel::oneshot::{Sender, channel};
use futures::future::LocalBoxFuture;
use futures::{FutureExt, executor::block_on};

use super::Lane;

/// Requests that are answered by hand, and which of them were sent.
#[derive(Default, Clone)]
struct Server(Rc<RefCell<Vec<u32>>>);

impl Server {
    fn work(&self, number: u32) -> (Sender<()>, LocalBoxFuture<'static, u32>) {
        let (done, answered) = channel();
        let sent = self.0.clone();
        let work = async move {
            sent.borrow_mut().push(number);
            answered.await.ok();
            number
        };
        (done, work.boxed_local())
    }
}

#[test]
fn what_was_given_up_is_over_before_the_next_is_sent() {
    let (server, mut lane) = (Server::default(), Lane::new(true));
    let (first, work) = server.work(1);
    let mut one = lane.ask(work);
    assert_eq!((&mut one.answer).now_or_never(), None);
    lane.give_up(one);
    // Given up before its turn, so never sent.
    let (_second, work) = server.work(2);
    let mut two = lane.ask(work);
    assert_eq!((&mut two.answer).now_or_never(), None);
    lane.give_up(two);
    let (third, work) = server.work(3);
    let mut three = lane.ask(work);
    assert_eq!((&mut three.answer).now_or_never(), None);
    assert_eq!(lane.clears().now_or_never(), None);
    assert_eq!(*server.0.borrow(), [1]);

    first.send(()).expect("it waits");
    assert_eq!(lane.clears().now_or_never(), Some(()));
    third.send(()).expect("it waits");
    assert_eq!(block_on(three.answer), 3);
    assert_eq!(*server.0.borrow(), [1, 3]);
}

#[test]
fn a_service_for_many_is_not_waited_for() {
    let (server, lane) = (Server::default(), Lane::new(false));
    let (_first, work) = server.work(1);
    let mut one = lane.ask(work);
    assert_eq!((&mut one.answer).now_or_never(), None);
    lane.give_up(one);
    let (second, work) = server.work(2);
    second.send(()).expect("it waits");
    assert_eq!(block_on(lane.ask(work).answer), 2);
}
