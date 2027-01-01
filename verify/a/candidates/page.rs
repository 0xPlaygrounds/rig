#[test]
fn removal_before_a_retry_does_not_rule_out_the_original() {
    let mut page = page();
    prompt(&mut page, "1", "hello");
    let first = asked(&mut page);
    page.take(&first, Err(Lost::Unknown));
    page.round();
    answer(&mut page, delta(10, 4, &[]));
    answer(&mut page, listed(&["a", "b"]));
    page.machines(Vec::new());
    assert_eq!(pending(&mut page), [("hello".to_owned(), Sending::Unknown)]);
}

#[test]
fn a_refused_tab_retry_does_not_rule_out_the_original() {
    let mut page = page();
    let action = Action::Prompt {
        target: key(&target("a")),
        text: "hello".to_owned(),
        queue: false,
        again: true,
    };
    assert!(page.act(action, "1".to_owned()));
    answer(&mut page, Reply::Rejected(Reject::Denied));
    assert_eq!(pending(&mut page), [("hello".to_owned(), Sending::Unknown)]);
}
