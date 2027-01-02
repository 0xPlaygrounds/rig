use super::{Ended, Former, Kept, Next, is_yes};
use rig_nodes::Target;

fn ended(next: bool) -> Ended {
    let target = Target {
        node: "local".to_owned(),
        session: "s".to_owned(),
        agent: "a".to_owned(),
    };
    let next = next.then(|| Next {
        target,
        name: "the helper".to_owned(),
        fox: Some("Kako".to_owned()),
    });
    let former = Former {
        name: "the builder".to_owned(),
    };
    Ended::new(former, next)
}

#[test]
fn she_says_who_has_ended_and_offers_the_next() {
    let mut kept = Kept::default();
    let said = |ended: &Ended, kept: &Kept| ended.says(kept).unwrap_or_default();
    assert_eq!(
        said(&ended(true), &kept),
        "the builder has ended. Tap me to talk to the helper."
    );
    assert!(said(&ended(false), &kept).ends_with("there is no other agent yet."));
    kept.keep("Is it done?".to_owned(), true);
    let with = said(&ended(true), &kept);
    assert!(
        with.contains("> Is it done?") && with.ends_with("send it to the helper."),
        "{with}"
    );
}

#[test]
fn what_is_kept_goes_out_once_and_in_order() {
    let mut kept = Kept::default();
    assert_eq!(kept.take(), None);
    kept.keep("first".to_owned(), false);
    kept.keep("second".to_owned(), true);
    assert!(kept.expire().is_empty(), "they are new");
    assert_eq!(kept.take(), Some(("first\nsecond".to_owned(), true)));
    assert_eq!(kept.take(), None);
}

#[test]
fn a_yes_counts_only_from_who_holds_the_key_and_was_asked() {
    let (mut ended, kept) = (ended(true), Kept::default());
    assert!(!ended.is_taken_by("Yes.", true), "nobody asked");
    assert!(
        ended
            .asks(&kept, true)
            .ends_with("Shall I turn to the helper?")
    );
    assert!(ended.is_taken_by("Yes.", true));
    assert!(!ended.is_taken_by("Yes, and stop the build.", true));
    assert!(!ended.is_taken_by("Yes.", false), "a yes from the room");
}

#[test]
fn an_open_microphone_takes_only_the_name() {
    let (mut ended, mut kept) = (ended(true), Kept::default());
    assert!(!ended.is_taken_by("Kako.", false), "nobody asked");
    kept.keep("Is it done?".to_owned(), true);
    let asks = ended.asks(&kept, false);
    assert!(
        asks.ends_with("To send it to the helper, say Kako, or tap me."),
        "{asks}"
    );
    for named in ["Kako.", "yes, Kako!", "Okay Kako", "Kakko", "Cako", "Kak"] {
        assert!(ended.is_taken_by(named, false), "{named}");
    }
    for other in [
        "Yes.",
        "Coco",
        "Kako is a fox.",
        "Tell Kako to stop.",
        "No, Kako",
        "",
    ] {
        assert!(!ended.is_taken_by(other, false), "{other}");
    }
}

#[test]
fn without_a_next_nothing_is_asked() {
    let mut ended = ended(false);
    assert!(
        ended
            .asks(&Kept::default(), true)
            .ends_with("no other agent yet.")
    );
    assert!(!ended.is_taken_by("yes", true));
}

#[test]
fn only_a_mere_yes_is_one() {
    for yes in ["Yes.", "yes", "Okay!", " sure "] {
        assert!(is_yes(yes), "{yes}");
    }
    for no in ["Yes, and stop the build.", "No.", "Yesterday", ""] {
        assert!(!is_yes(no), "{no}");
    }
}
