use super::*;

fn lines(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|line| (*line).to_owned()).collect()
}

fn asked(until: &[&str], pending: &[&str]) -> Asked {
    Asked {
        label: "deploy".to_owned(),
        check: "deployctl status".to_owned(),
        until: lines(until),
        pending: lines(pending),
    }
}

/// What the agent is told after each of `answers`, 45 seconds apart, to one
/// wait: the first word after its label, or nothing. Also what it still
/// waits on.
fn told(asked: Asked, answers: &[Result<&str, &str>]) -> (Vec<Option<String>>, usize) {
    let Ok(wait) = Wait::parse(asked.clone()) else {
        return (Vec::new(), 0);
    };
    let mut waits = Waits::default()
        .with(vec![asked], &[], 0)
        .unwrap_or_default();
    let mut at = 0;
    let news = answers.iter().map(|answer| {
        at += 45;
        let answer = match answer {
            Ok(said) => Said::parse(said).ok_or_else(|| "nothing".to_owned()),
            Err(why) => Err((*why).to_owned()),
        };
        let news = waits.answer(&wait, &answer, at)?;
        let kinds = ["is over", "in neither", "has failed"];
        let kind = kinds.into_iter().find(|kind| news.contains(kind));
        kind.map(str::to_owned)
    });
    let news = news.collect();
    (news, waits.iter().count())
}

/// Which of `news` say what.
fn said(news: &[Option<String>]) -> Vec<(usize, &str)> {
    let said = news.iter().enumerate();
    said.filter_map(|(at, news)| Some((at, news.as_deref()?)))
        .collect()
}

#[test]
fn only_a_listed_whole_first_line_ends_a_wait() {
    let answers = [
        Ok("in_progress\ncompleted"),
        Ok("not completed"),
        Ok("in_progress"),
        Ok("completed\nfailure"),
    ];
    let (news, left) = told(asked(&["completed"], &["in_progress"]), &answers);
    assert_eq!((said(&news), left), (vec![(3, "is over")], 0));
}

#[test]
fn an_unlisted_line_that_stays_is_told_once_and_the_wait_goes_on() {
    let answers = [
        Ok("building"),
        Ok("<html>"),
        Ok("building"),
        Ok("verifying"),
        Ok("verifying"),
        Ok("building"),
        Ok("verifying"),
        Ok("verifying"),
        Ok("rolled_back"),
        Ok("rolled_back"),
    ];
    let (news, left) = told(asked(&["live"], &["building"]), &answers);
    assert_eq!(said(&news), [(4, "in neither"), (9, "in neither")]);
    assert_eq!(left, 1);
}

#[test]
fn without_waiting_lines_every_other_line_waits() {
    let answers = [Ok("12"), Ok("12"), Ok("10"), Ok("0")];
    let (news, _) = told(asked(&["0"], &[]), &answers);
    assert_eq!(said(&news), [(3, "is over")]);
}

#[test]
fn a_failing_check_is_told_once_an_outage_after_five_minutes() {
    let mut answers = vec![Err("HTTP 401"); 9];
    answers.push(Ok("in_progress"));
    // A blank answer is none.
    answers.extend([Ok(" \n"); 9]);
    let (news, left) = told(asked(&["completed"], &["in_progress"]), &answers);
    assert_eq!(said(&news), [(7, "has failed"), (17, "has failed")]);
    assert_eq!(left, 1);
}

#[test]
fn a_call_that_cannot_be_taken_changes_nothing() {
    let waits = Waits::default()
        .with(vec![asked(&["live"], &[])], &[], 0)
        .unwrap_or_default();
    let refused = |add: Vec<Asked>, end: &[&str]| waits.with(add, &lines(end), 0).err();
    let deploy = "deploy".to_owned();
    assert_eq!(refused(vec![], &[]), Some(Refused::Nothing));
    assert_eq!(refused(vec![Asked::default()], &[]), Some(Refused::Blank));
    assert_eq!(
        refused(vec![asked(&[], &[])], &[]),
        Some(Refused::NoLines(deploy))
    );
    assert_eq!(
        refused(vec![], &["CI"]),
        Some(Refused::Unknown("CI".to_owned()))
    );

    // A label names one wait.
    let again = waits
        .with(vec![asked(&["up"], &[])], &[], 9)
        .unwrap_or_default();
    assert_eq!(
        again.iter().map(|(_, since)| since).collect::<Vec<_>>(),
        [9]
    );
    let ended = waits.with(vec![], &lines(&["deploy"]), 9);
    assert_eq!(ended, Ok(Waits::default()));
}

/// What is saved says since when a check fails, so a restart keeps it.
#[test]
fn a_failing_wait_keeps_since_when() {
    let deploy = asked(&["live"], &["building"]);
    let mut waits = Waits::default()
        .with(vec![deploy.clone()], &[], 0)
        .unwrap_or_default();
    let Ok(wait) = Wait::parse(deploy) else {
        return;
    };
    let mut since = |answer: Result<&str, &str>, at| {
        let answer = answer
            .map_err(str::to_owned)
            .and_then(|said| Said::parse(said).ok_or_else(String::new));
        waits.answer(&wait, &answer, at);
        waits.failing(&wait)
    };
    assert_eq!(since(Ok("building"), 45), None);
    assert_eq!(since(Err("HTTP 401"), 90), Some(90));
    assert_eq!(since(Err("HTTP 502"), 135), Some(90));
    assert_eq!(since(Ok("building"), 180), None);
}
